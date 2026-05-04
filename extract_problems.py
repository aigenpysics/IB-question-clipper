"""
모의고사 PDF에서 문제(혹은 하위 문항) 영역을 잘라 PNG로 저장한다.
결과는 모의고사별 폴더로 떨어진다 (ZIP 압축은 사용자가 검수 후 직접).

사용법:
    python extract_problems.py
    python extract_problems.py --input input --output output --dpi 300 --clean

출력:
    output/{pdf_stem}/
        ├── {pdf_stem} 1번.png            (객관식)
        ├── {pdf_stem} 1번 A.png          (서술형 하위 문항 (a))
        ├── {pdf_stem} 1번 B.png
        └── ...
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF


# ---------------------------------------------------------------------------
# 정규식 / 상수
# ---------------------------------------------------------------------------
NUM_PREFIX = re.compile(r"^\s*(\d{1,2})\s*\.\s*$")
SUB_PREFIX = re.compile(r"^\s*\(([a-z])\)\s*$")
# 블록 텍스트 시작이 `(letter)` 인지 — sub/sub-sub anchor 라인 식별용
SUB_LINE_PREFIX = re.compile(r"^\s*\([a-z]+\)\s")

# IB 시험지 안내문 키워드 (전부 소문자 substring 매칭).
# carry-over 검출 시 "본문이 아님" 으로 거르고, 빈-답안 페이지 식별에도 쓴다.
CARRY_OVER_MARKERS = (
    "continues on the following page",
)
# "Question 3 continued" 같은 헤더 — `"question " + "continued"` 동시 포함으로 매칭.
DO_NOT_WRITE_MARKERS = (
    "do not write",
    "answers written on this page",
    "will not be marked",
    "blank page",
    "this page is intentionally left blank",
)
# 페이지의 위 8% / 아래 8% 는 헤더/푸터 영역 (페이지 번호, 시험 코드, 바코드)
HEADER_BAND = 0.08
FOOTER_BAND = 0.92  # 1.0 - HEADER_BAND

# carry-over case 1 스캔 시: 본문으로 간주할 최소 폭 (컬럼폭 대비)
INTRO_MIN_WIDTH_RATIO = 0.30
# base-indent (top "N." 들여쓰기) 와 sub-indent ("(a)" 들여쓰기) 사이의 분리 임계값.
# 이 값보다 더 들여쓰여진 것은 (i)/(ii) sub-sub 등으로 보고 case 1 본문에서 제외.
BASE_INDENT_TOLERANCE_RATIO = 0.07  # page_width 대비
# 이전 sub 의 질문 줄(한 줄 분량) 을 case 1 스캔 시 스킵할 세로 거리 (pt). IB 11pt 폰트
# + 14pt 행간 기준 한 줄 ≈ 14pt; 18pt 면 안전하게 한 줄 건너뜀.
SCAN_SKIP_LINE_PT = 18


# ---------------------------------------------------------------------------
# 데이터 클래스
# ---------------------------------------------------------------------------
@dataclass
class Anchor:
    """추출 단위의 시작 앵커.

    kind:
        'top'  — 최상위 문제 (객관식 또는 서술형 N번)
        'sub'  — 서술형 하위 문항 (a)/(b)/(c)
    """
    number: int          # 최상위 문제 번호
    sub: str | None      # 'A'/'B'/'C' or None
    kind: str
    page_index: int
    column: int
    x: float
    y: float


@dataclass
class PageLayout:
    page_index: int
    width: float
    height: float
    columns: int
    column_bounds: list[tuple[float, float]]


# ---------------------------------------------------------------------------
# 페이지별 캐시 (PDF 한 개 처리하는 동안만 유효; process_pdf 진입 시 초기화)
# ---------------------------------------------------------------------------
_blocks_cache: dict[int, list[tuple[float, float, float, float, str]]] = {}
_strokes_cache: dict[int, list[tuple[float, float, float]]] = {}
_footer_y_cache: dict[int, float] = {}
_header_end_cache: dict[int, float] = {}


def _reset_page_cache() -> None:
    _blocks_cache.clear()
    _strokes_cache.clear()
    _footer_y_cache.clear()
    _header_end_cache.clear()


# ---------------------------------------------------------------------------
# 마커/패턴 식별
# ---------------------------------------------------------------------------
def _is_marker_text(txt: str) -> bool:
    """페이지 푸터/헤더에 흔히 등장하는 안내문(carry-over 검출 시 무시 대상)."""
    low = txt.lower()
    for kw in CARRY_OVER_MARKERS:
        if kw in low:
            return True
    if "question " in low and "continued" in low:
        return True
    return False


def _is_do_not_write_marker(txt: str) -> bool:
    low = txt.lower().strip()
    return any(kw in low for kw in DO_NOT_WRITE_MARKERS)


def _is_dotted_answer_line(txt: str) -> bool:
    """답안 점선 줄(`. . . . .` 등) 식별. 본문 검출에서 제외용.

    PDF 마다 점선 글리프가 다른 코드포인트로 인코딩될 수 있어 글자 자체를
    매칭하기보다 *영숫자가 없다* 라는 약한 조건으로 본다 (충분히 길고).
    """
    s = txt.strip()
    if len(s) < 10:
        return False
    return not any(c.isalnum() for c in s)


# ---------------------------------------------------------------------------
# 페이지 텍스트/도형 추출 (캐시됨)
# ---------------------------------------------------------------------------
def _text_blocks(page: fitz.Page) -> list[tuple[float, float, float, float, str]]:
    cached = _blocks_cache.get(page.number)
    if cached is not None:
        return cached
    out: list[tuple[float, float, float, float, str]] = []
    for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
        if text and text.strip():
            out.append((x0, y0, x1, y1, text))
    _blocks_cache[page.number] = out
    return out


def _wide_thin_strokes(page: fitz.Page) -> list[tuple[float, float, float]]:
    """답안 박스 stroke 후보. (y0, y1, width) 리스트.

    `height ≤ 1.5 pt` 이면서 페이지 폭의 50% 이상인 가로선만 — IB 답안 박스
    상/하단 stroke 가 이 패턴이다.
    """
    cached = _strokes_cache.get(page.number)
    if cached is not None:
        return cached
    rect = page.rect
    out: list[tuple[float, float, float]] = []
    for d in page.get_drawings():
        r = d.get("rect")
        if not r:
            continue
        if r.height > 1.5:
            continue
        if r.width < rect.width * 0.5:
            continue
        out.append((r.y0, r.y1, r.width))
    _strokes_cache[page.number] = out
    return out


# ---------------------------------------------------------------------------
# 페이지 영역 보조 함수 (텍스트 마진, 푸터, 헤더, 첫 콘텐츠 y)
# ---------------------------------------------------------------------------
def text_x_margin(page: fitz.Page) -> tuple[float, float]:
    """페이지 본문(=상하 8% header/footer 제외) 텍스트 블록의 좌·우 끝.

    이전 버전은 '폭 70% 이상 블록 = header/footer' 라는 잘못된 가정으로
    `(a)` 가 포함된 긴 본문 줄까지 헤더로 판정해 col_x0 가 그래프 축 라벨
    같은 짧은 텍스트의 x 로 밀려나는 문제가 있었다. 이로 인해 sub-anchor
    들여쓰기 체크가 실패해 sub 가 하나도 검출되지 않는 페이지가 생겼다.
    이제는 위치(상하 8%)만 보고 거른다 — 헤더/풋터는 폭이 아니라 *위치* 로
    분리된다는 IB 시험지의 실제 구조를 따른다.
    """
    rect = page.rect
    blocks = _text_blocks(page)
    if not blocks:
        return rect.x0, rect.x1
    h = rect.height
    body = [b for b in blocks if h * HEADER_BAND < b[1] and b[3] < h * FOOTER_BAND]
    src = body if body else blocks
    left = min(b[0] for b in src)
    right = max(b[2] for b in src)
    # 안전 패딩
    left = max(rect.x0, left - 4)
    right = min(rect.x1, right + 4)
    return left, right


def find_footer_y(page: fitz.Page) -> float:
    """페이지 본문이 끝나는 y. 그 아래는 바코드/페이지번호/공백.

    IB 시험지 페이지 하단에는 그래픽으로 그려진 바코드 + 페이지 코드가 있어
    단순히 bottom-8% 좁은 텍스트만 보면 그 위 공백·바코드가 클립에 포함된다.
    그래서 다음을 모두 후보로 본 뒤 가장 *작은* y(=가장 위쪽 컷)를 반환:

    1) "(This question continues on the following page)" 마커가 있으면 마커
       *바로 위* 까지 (마커는 본문이 아니므로 클립에 넣지 않는다).
    2) 마지막 본문 텍스트(상하 8%, 마커 제외) 또는 마지막 wide answer-box stroke
       의 y1 + 작은 여백 — 답안 끝 직후로 클립을 잘라 빈공간/바코드 제거.
       단 마커가 있으면 마커 위쪽으로 캡 (마커 텍스트 일부가 클립에 잘려
       들어오는 시각적 아티팩트 방지).
    3) bottom-8% 영역의 좁은 텍스트(페이지번호, 'Turn over', '24EPNN') 시작 y.
    4) 마지막 페이지(또는 문제 끝) 의 그래픽 바코드 시작 y — get_drawings 에서
       page width 50% 미만, 가로선이 아닌 직사각형/도형 묶음의 가장 위쪽.
    """
    cached = _footer_y_cache.get(page.number)
    if cached is not None:
        return cached
    rect = page.rect
    h = rect.height
    candidates: list[float] = []

    blocks = _text_blocks(page)

    # 마커 위치 추출 (bottom 영역으로 한정 — 본문 안의 같은 문장은 본문이라 보장 못함)
    marker_y0_min: float | None = None
    for x0, y0, x1, y1, txt in blocks:
        if y0 < h * 0.5:  # 페이지 하단 절반에 있는 마커만
            continue
        if _is_marker_text(txt):
            if marker_y0_min is None or y0 < marker_y0_min:
                marker_y0_min = y0

    # 1) 마커가 있으면 마커 *위* 까지 (마커 자체는 메타라 본문에서 제외)
    if marker_y0_min is not None:
        candidates.append(marker_y0_min - 2)

    # 2) 마지막 의미있는 본문/박스 stroke + 여유 여백
    last_text_y1 = 0.0
    for x0, y0, x1, y1, txt in blocks:
        if y0 < h * HEADER_BAND or y0 > h * FOOTER_BAND:
            continue
        if _is_marker_text(txt) or _is_do_not_write_marker(txt):
            continue
        last_text_y1 = max(last_text_y1, y1)
    last_stroke_y1 = 0.0
    for y0_s, y1_s, _w in _wide_thin_strokes(page):
        if y0_s < h * HEADER_BAND or y0_s > h * FOOTER_BAND:
            continue
        last_stroke_y1 = max(last_stroke_y1, y1_s)
    last_meaningful = max(last_text_y1, last_stroke_y1)
    if last_meaningful > 0:
        cap = last_meaningful + 24
        # 마커가 있고 cap 이 마커 *내부* 에 떨어지면, 마커 직전까지로 줄인다.
        if marker_y0_min is not None and cap > marker_y0_min - 2:
            cap = marker_y0_min - 2
        candidates.append(cap)

    # 3) bottom-8% 좁은 텍스트 (페이지번호, "Turn over", 시험 코드)
    cutoff = h * FOOTER_BAND
    for x0, y0, x1, y1, _ in blocks:
        if y0 < cutoff:
            continue
        if (x1 - x0) > rect.width * 0.5:
            continue
        candidates.append(y0)

    # 4) 페이지 하단 그래픽 바코드 — 가로선이 아닌 직사각형/도형 모음의 가장 위쪽 y0.
    # 마지막 sub (end=None) 이 마지막 페이지로 흘러 내려갔을 때 바코드까지 클립에
    # 들어가는 것을 막는다. bottom-25% 영역 + 페이지 폭 50% 미만 으로 한정.
    barcode_top: float | None = None
    bottom_quarter = h * 0.75
    for d in page.get_drawings():
        r = d.get("rect")
        if not r:
            continue
        if r.y0 < bottom_quarter:
            continue
        if r.width >= rect.width * 0.5:
            continue
        # 가로선(answer box stroke) 은 제외 — 이미 stroke 후보로 처리됨
        if r.height <= 1.5 and r.width >= rect.width * 0.3:
            continue
        if barcode_top is None or r.y0 < barcode_top:
            barcode_top = r.y0
    if barcode_top is not None:
        candidates.append(barcode_top - 4)

    result = min(candidates) if candidates else h
    _footer_y_cache[page.number] = result
    return result


def find_first_content_y_in_col(page: fitz.Page, col_x0: float, col_x1: float,
                                 after_y: float = 0.0) -> float:
    """주어진 컬럼 안에서 after_y 이상에 있는 첫 *콘텐츠* 블록 y0.

    "(Question N continued)" 같은 carry-over 마커와 점선 답안 줄은 콘텐츠가
    아니므로 스킵한다 — 그렇지 않으면 다음 페이지로 넘어갈 때 cur_top 이
    상단 마커 라인에 잡혀, 직전 sub 의 클립 끝부분에 마커 텍스트가 떠 있는
    조각이 따라 들어간다.
    """
    blocks = _text_blocks(page)
    candidates: list[float] = []
    for x0, y0, x1, y1, txt in blocks:
        cx = (x0 + x1) / 2
        if cx < col_x0 or cx > col_x1:
            continue
        if y0 < after_y - 0.5:
            continue
        if _is_marker_text(txt):
            continue
        if _is_dotted_answer_line(txt):
            continue
        candidates.append(y0)
    return min(candidates) if candidates else after_y


def find_header_end_y(page: fitz.Page) -> float:
    """페이지 상단의 isolated header(페이지번호/시험코드)가 끝나는 y. 없으면 0.

    - 페이지 처음 8% 영역에 있는 좁은 폭(<페이지 width의 60%) 텍스트만 헤더 후보.
      옵션 라인 등 본문 텍스트는 보통 페이지 위 8% 안에 잡히지 않으므로 안전하다.
    - 헤더 후보들의 y1(블록 하단) 중 가장 큰 값을 헤더가 끝나는 y로 본다.
    """
    cached = _header_end_cache.get(page.number)
    if cached is not None:
        return cached
    rect = page.rect
    cutoff = rect.height * HEADER_BAND
    bottoms: list[float] = []
    for x0, y0, x1, y1, _ in _text_blocks(page):
        if y0 > cutoff:
            continue
        if (x1 - x0) > rect.width * 0.6:
            continue
        bottoms.append(y1)
    result = max(bottoms) if bottoms else 0.0
    _header_end_cache[page.number] = result
    return result


def is_do_not_write_page(page: fitz.Page) -> bool:
    """본문(상하 8% 제외) 영역에 'Please do not write...' 안내문만 있는 페이지.

    문제 사이에 끼어 있는 빈 답안페이지가 sub 클립에 통째로 흡수돼 거대한
    공백·바코드 영역을 만드는 걸 막기 위한 가드.
    """
    rect = page.rect
    h = rect.height
    has_marker = False
    for x0, y0, x1, y1, txt in _text_blocks(page):
        if y0 < h * HEADER_BAND or y0 > h * FOOTER_BAND:
            continue
        low = txt.lower().strip()
        if not low:
            continue
        if _is_do_not_write_marker(low):
            has_marker = True
            continue
        # 마커가 아닌 본문 — 진짜 콘텐츠가 있는 페이지
        return False
    return has_marker


# ---------------------------------------------------------------------------
# carry-over (다음 sub 의 intro 본문이 직전 sub 클립으로 흡수되지 않게 재배치)
# ---------------------------------------------------------------------------
def find_carry_over_start(doc: fitz.Document, layouts: list[PageLayout],
                           prev_anchor: Anchor, cur_anchor: Anchor,
                           *, prev_content_y: float | None = None,
                           prev_original_y: float | None = None) -> tuple[int, float] | None:
    """직전 sub 클립이 다음 sub 의 intro 본문을 흡수하지 않게 cur_anchor 의 시작
    좌표를 *뒤로* 당겨 반환. 재배치가 불필요하면 None.

    두 가지 시나리오:

    case 1) prev 페이지 안에서 prev 의 답안 영역 *뒤* 에 본문이 더 있는 경우.
       prev 의 질문 줄(prev.y) 보다 충분히 아래, cur.y(또는 footer)보다 위에 있는
       *base-indent* 본문 텍스트 줄들의 가장 위쪽 y 로 cur 를 당긴다.
       - 답안 박스 stroke 검출에 의존하지 않는다(답안 박스가 단일 rect 으로
         그려진 PDF 에서도 동작). 점선 답안 줄과 (i)/(ii) sub-sub 들여쓰기,
         페이지 마커는 모두 제외한다.
       - prev 가 이미 case 1 으로 *자기 페이지의 intro* 시작 (= prev_anchor.y)
         으로 당겨졌다면, prev_anchor.y ~ prev_original_y 구간은 prev 자신의 intro
         이지 cur 의 intro 가 아니다. 이 구간을 다시 cur 후보로 잡지 않도록 스캔
         하한을 prev_original_y 로 끌어올린다 (예: (a)/(b)/(c) 가 같은 페이지에
         있고 (b) 가 자기 intro 로 당겨진 직후 (c) 를 처리할 때 (b) 의 두 번째
         intro 줄 — "The half-life..." — 을 (c) 로 끌어가는 사고 방지).

    case 2) prev/cur 가 다른 페이지이고 cur 페이지의 헤더 영역과 cur.y 사이에
       cur 의 intro 가 떠 있는 경우. prev 클립이 cur 페이지 위쪽까지 흡수하지
       않도록 cur 를 *cur 페이지의 첫 본문 줄* 로 옮긴다. case 1 이 실패한
       뒤에만 시도되므로 prev 의 case-1 재배치 여부와 무관하게 안전하다 —
       case 1 스캔에서 prev 의 본문이 발견되지 않았다는 것 자체가 prev 와
       cur 사이에 prev 잔여 본문이 없다는 신호이기 때문.
    """
    if cur_anchor.page_index < prev_anchor.page_index:
        return None

    # ----- case 1: prev 페이지의 base-indent 본문 -----
    src_pi = prev_anchor.page_index
    page = doc[src_pi]
    layout = layouts[src_pi]
    col_x0, col_x1 = layout.column_bounds[prev_anchor.column]
    col_w = col_x1 - col_x0
    page_w = layout.width
    footer_y = find_footer_y(page)
    y_hi = min(cur_anchor.y, footer_y) if cur_anchor.page_index == src_pi else footer_y

    # head 앵커는 .y 가 top("N.") 의 y 로 합성돼 있어 첫 sub 의 실제 줄 y 와 다를 수
    # 있다. 그 경우 첫 sub 윗쪽 본문(질문 공통 intro: 도식·데이터 등) 이 case 1 에
    # 잘못 잡히므로, 호출자가 알려준 prev_content_y(=원본 첫 sub.y) 를 우선 사용.
    scan_lower_y = max(prev_anchor.y, prev_content_y if prev_content_y is not None else 0.0)
    # prev 가 case-1 same-page 재배치된 경우 prev.y 는 intro 시작으로 끌려와 있다.
    # prev_original_y(=재배치 전 sub anchor y) 까지는 prev 자신의 영역이므로 스킵.
    if prev_original_y is not None:
        scan_lower_y = max(scan_lower_y, prev_original_y)

    body_ys: list[float] = []
    for x0, y0, x1, y1, txt in _text_blocks(page):
        if y0 < scan_lower_y + SCAN_SKIP_LINE_PT:  # prev 의 질문 줄 스킵
            continue
        if y0 > y_hi - 2:
            continue
        if (x1 - x0) < col_w * INTRO_MIN_WIDTH_RATIO:
            continue
        # base-indent 만 본문으로 인정 — (i)/(ii) sub-sub 라인 제외
        if x0 - col_x0 > page_w * BASE_INDENT_TOLERANCE_RATIO:
            continue
        if _is_marker_text(txt):
            continue
        if _is_dotted_answer_line(txt):
            continue
        # 다음 sub anchor 자체의 라인("(b)\t...") 은 prev 의 콘텐츠지 cur 의 intro 가
        # 아니다. prev 가 case 1 으로 자기 페이지 위쪽으로 당겨졌을 때 (b) 의 sub
        # 본문 줄이 다음-cur(=(c)) 의 intro 로 잡혀 (b) 내용이 통째로 (c) 클립으로
        # 빨려가는 사고를 막는다.
        if SUB_LINE_PREFIX.match(txt):
            continue
        body_ys.append(y0)
    if body_ys:
        return (src_pi, min(body_ys) - 4)

    # ----- case 2: cur 페이지의 cur 위쪽 본문 (페이지 넘어가는 경우만) -----
    if cur_anchor.page_index == prev_anchor.page_index:
        return None
    cur_page = doc[cur_anchor.page_index]
    cur_layout = layouts[cur_anchor.page_index]
    c_col_x0, c_col_x1 = cur_layout.column_bounds[cur_anchor.column]
    c_col_w = c_col_x1 - c_col_x0
    c_page_w = cur_layout.width
    header_end = find_header_end_y(cur_page)

    # 단일 패스로 (i) 진짜 intro 가 있는지 확인 (= base-indent 의 wide body 한 개 이상)
    # (ii) 재배치할 첫 본문 줄 y 를 동시에 찾는다. 마커/점선/sub-prefix 라인은 모두
    # 스킵하고, 그 외 가장 위쪽 줄을 cur 의 새 시작으로 본다.
    earliest_body_y: float | None = None
    has_wide_body = False
    for x0, y0, x1, y1, txt in _text_blocks(cur_page):
        if y0 < header_end + 2:
            continue
        if y0 >= cur_anchor.y - 1:
            continue
        if _is_marker_text(txt):
            continue
        if _is_dotted_answer_line(txt):
            continue
        if SUB_LINE_PREFIX.match(txt):
            continue
        if earliest_body_y is None or y0 < earliest_body_y:
            earliest_body_y = y0
        if (x1 - x0) >= c_col_w * INTRO_MIN_WIDTH_RATIO and \
                x0 - c_col_x0 <= c_page_w * BASE_INDENT_TOLERANCE_RATIO:
            has_wide_body = True
    if not has_wide_body or earliest_body_y is None:
        return None
    return (cur_anchor.page_index, max(header_end + 2, earliest_body_y - 2))


# ---------------------------------------------------------------------------
# 컬럼 감지
# ---------------------------------------------------------------------------
def detect_columns(page: fitz.Page) -> PageLayout:
    """IB 시험지는 객관식·서술형 모두 표준이 1열이다. 텍스트 블록의 좌·우 끝까지를
    1열의 column_bounds로 사용해 IB 페이지 마진의 hatch를 자동 제외한다."""
    rect = page.rect
    margin_l, margin_r = text_x_margin(page)
    return PageLayout(page.number, rect.width, rect.height, 1, [(margin_l, margin_r)])


def column_of_x(layout: PageLayout, x: float) -> int:
    for i, (x0, x1) in enumerate(layout.column_bounds):
        if x0 <= x <= x1:
            return i
    return 0


# ---------------------------------------------------------------------------
# 시험지 형식 자동 감지
# ---------------------------------------------------------------------------
def detect_essay_mode(doc: fitz.Document) -> bool:
    """앞쪽 페이지에서 '(a)' 패턴 span이 일정 수 이상 보이면 서술형."""
    sub_count = 0
    scan_pages = min(8, doc.page_count)
    for pi in range(scan_pages):
        d = doc[pi].get_text("dict")
        for b in d.get("blocks", []):
            if b.get("type", 0) != 0:
                continue
            for ln in b.get("lines", []):
                for sp in ln.get("spans", []):
                    if SUB_PREFIX.match(sp.get("text", "")):
                        sub_count += 1
                        if sub_count >= 3:
                            return True
    return False


# ---------------------------------------------------------------------------
# 앵커 수집 (객관식 / 서술형 공용)
# ---------------------------------------------------------------------------
def find_top_anchors(doc: fitz.Document, layouts: list[PageLayout], max_num: int) -> list[Anchor]:
    """최상위 N번(`1.` 등) 앵커 수집."""
    candidates: list[Anchor] = []
    for page in doc:
        layout = layouts[page.number]
        d = page.get_text("dict")
        for block in d.get("blocks", []):
            if block.get("type", 0) != 0:
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                if not spans:
                    continue
                first = spans[0]
                txt = first.get("text", "")
                m = NUM_PREFIX.match(txt)
                if not m:
                    continue
                num = int(m.group(1))
                if num < 1 or num > max_num:
                    continue
                x = first["bbox"][0]
                y = first["bbox"][1]
                col = column_of_x(layout, x)
                col_x0 = layout.column_bounds[col][0]
                if x - col_x0 > layout.width * HEADER_BAND:
                    continue
                candidates.append(Anchor(
                    number=num, sub=None, kind="top",
                    page_index=page.number, column=col, x=x, y=y,
                ))

    candidates.sort(key=lambda a: (a.page_index, a.column, a.y, a.x))
    chosen: dict[int, Anchor] = {}
    expected = 1
    for c in candidates:
        if c.number == expected:
            chosen[expected] = c
            expected += 1
            if expected > max_num:
                break
    return [chosen[n] for n in sorted(chosen.keys())]


def find_sub_anchors_for(doc: fitz.Document, layouts: list[PageLayout],
                          start: Anchor, end: Anchor | None) -> list[Anchor]:
    """start ~ end(다음 top) 범위 안에서 (a)/(b)/(c) 하위 앵커를 수집."""
    candidates: list[Anchor] = []
    last_page = end.page_index if end else doc.page_count - 1

    for pi in range(start.page_index, last_page + 1):
        page = doc[pi]
        layout = layouts[pi]
        d = page.get_text("dict")
        for block in d.get("blocks", []):
            if block.get("type", 0) != 0:
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                # `(a)` 가 `1.` 뒤 같은 라인에 등장할 수 있으니 모든 span 검사
                for sp in spans:
                    txt = sp.get("text", "")
                    m = SUB_PREFIX.match(txt)
                    if not m:
                        continue
                    letter = m.group(1)
                    x = sp["bbox"][0]
                    y = sp["bbox"][1]
                    col = column_of_x(layout, x)
                    col_x0 = layout.column_bounds[col][0]
                    # sub는 top보다 안쪽에 들여쓰여 있어야 한다
                    if x - col_x0 < layout.width * 0.04:
                        continue
                    if x - col_x0 > layout.width * 0.20:
                        continue
                    # start 이전, end 이후는 제외 (start와 같은 라인은 허용)
                    if pi == start.page_index and y < start.y - 0.5:
                        continue
                    if end and pi == end.page_index and y >= end.y - 0.5:
                        continue
                    candidates.append(Anchor(
                        number=start.number, sub=letter.upper(), kind="sub",
                        page_index=pi, column=col, x=x, y=y,
                    ))

    # 중복 제거 + 알파벳 순차 매칭 (a, b, c, ...)
    candidates.sort(key=lambda a: (a.page_index, a.column, a.y, a.x))
    chosen: list[Anchor] = []
    expected_letter = "A"
    for c in candidates:
        if c.sub == expected_letter:
            chosen.append(c)
            expected_letter = chr(ord(expected_letter) + 1)
    return chosen


# ---------------------------------------------------------------------------
# 영역 산출 + 렌더
# ---------------------------------------------------------------------------
def slice_rects_for(doc: fitz.Document, start: Anchor, end: Anchor | None,
                    layouts: list[PageLayout]) -> list[tuple[int, fitz.Rect]]:
    """start ~ end 사이의 (page_idx, clip_rect) 목록.

    같은 컬럼 안에서는 footer 위까지만 잡고, 다음 컬럼/페이지로 넘어갈 때는
    그 컬럼의 첫 콘텐츠 y를 cur_top으로 설정해 페이지 헤더/빈 영역을 회피한다.
    end가 None이면 마지막 anchor(=문제 끝까지) — 그 페이지의 footer 위까지로 자른다.

    'Please do not write on this page' 빈 답안 페이지는 본문 콘텐츠가 없으므로
    클립에서 통째로 스킵한다 — 그렇지 않으면 거대한 공백·바코드 영역이 다음
    문제로 흡수된다.
    """
    rects: list[tuple[int, fitz.Rect]] = []
    cur_page = start.page_index
    cur_col = start.column
    cur_top = start.y - 2
    page_count = doc.page_count

    def advance_page() -> bool:
        """do-not-write 페이지를 건너뛰며 cur_page 를 다음 본문 페이지로 이동.
        성공하면 cur_top 도 갱신하고 True 반환, 더 갈 곳이 없으면 False."""
        nonlocal cur_page, cur_col, cur_top
        while True:
            cur_page += 1
            cur_col = 0
            if cur_page >= page_count:
                return False
            # end 너머로 넘어가도 더 진행할 이유 없음
            if end is not None and end.page_index < cur_page:
                return False
            if is_do_not_write_page(doc[cur_page]):
                continue
            new_layout = layouts[cur_page]
            new_x0, _new_x1 = new_layout.column_bounds[0]
            new_page = doc[cur_page]
            header_end = find_header_end_y(new_page)
            first_body_y = find_first_content_y_in_col(new_page, new_x0, _new_x1, header_end + 2)
            cur_top = max(header_end + 2, first_body_y - 4)
            return True

    while True:
        layout = layouts[cur_page]
        col_x0_raw, col_x1 = layout.column_bounds[cur_col]
        # 시작 앵커가 속한 페이지·컬럼이면 좌측 경계를 앵커 x 안쪽으로 보정해 "N." 프리픽스가
        # text_x_margin의 페이지간 편차로 잘려나가지 않게 한다.
        if cur_page == start.page_index and cur_col == start.column:
            col_x0 = min(col_x0_raw, start.x - 4)
        else:
            col_x0 = col_x0_raw
        page = doc[cur_page]
        footer_y = find_footer_y(page)
        col_bottom = min(layout.height, footer_y - 4) if footer_y < layout.height else layout.height

        # end가 같은 페이지·같은 컬럼에 있으면 거기서 종료
        if end is not None and end.page_index == cur_page and end.column == cur_col:
            end_y = min(end.y - 1, col_bottom)
            if end_y > cur_top + 1:
                rects.append((cur_page, fitz.Rect(col_x0, cur_top, col_x1, end_y)))
            return rects

        # end가 없는 경우: 마지막 컬럼/페이지를 footer 위까지만 추가하고 종료
        if end is None:
            has_next = False
            next_top = 0.0
            if cur_col + 1 < layout.columns:
                next_x0, next_x1 = layout.column_bounds[cur_col + 1]
                next_top = find_first_content_y_in_col(page, next_x0, next_x1, 0)
                if next_top < footer_y - 10:
                    has_next = True
            if cur_top < col_bottom - 1:
                rects.append((cur_page, fitz.Rect(col_x0, cur_top, col_x1, col_bottom)))
            if not has_next:
                return rects
            cur_col += 1
            cur_top = max(0.0, next_top - 4)
            continue

        # 일반 진행: 현재 컬럼 끝까지 잡고 다음 컬럼/페이지로
        if cur_top < col_bottom - 1:
            rects.append((cur_page, fitz.Rect(col_x0, cur_top, col_x1, col_bottom)))

        if cur_col + 1 < layout.columns:
            cur_col += 1
            next_x0, next_x1 = layout.column_bounds[cur_col]
            cur_top = max(0.0, find_first_content_y_in_col(page, next_x0, next_x1, 0) - 4)
        else:
            if not advance_page():
                return rects

        if end is not None and end.page_index < cur_page:
            return rects


def render_clip(page: fitz.Page, clip: fitz.Rect, dpi: int) -> fitz.Pixmap:
    return page.get_pixmap(clip=clip, dpi=dpi, alpha=False)


def stack_pixmaps_vertically(pixmaps: list[fitz.Pixmap]) -> fitz.Pixmap:
    if len(pixmaps) == 1:
        return pixmaps[0]
    width = max(p.width for p in pixmaps)
    height = sum(p.height for p in pixmaps)
    cs = pixmaps[0].colorspace
    n = pixmaps[0].n
    dst_stride = width * n
    # 흰색 배경 위에 각 pixmap 행을 그대로 덧붙여 합친다.
    # (Pixmap.copy 는 source 의 irect 가 page 좌표계에 그대로 남아있어 destination
    # 의 origin (0,0) 과 겹치지 않을 때 아무것도 복사되지 않는 문제가 있어 직접 byte 복사 사용.)
    out_buf = bytearray(b"\xff" * (dst_stride * height))
    y = 0
    for p in pixmaps:
        src = p.samples
        src_stride = p.stride
        row_bytes = p.width * n
        for row in range(p.height):
            src_off = row * src_stride
            dst_off = (y + row) * dst_stride
            out_buf[dst_off:dst_off + row_bytes] = src[src_off:src_off + row_bytes]
        y += p.height
    return fitz.Pixmap(cs, width, height, bytes(out_buf), False)


def trim_top_and_bottom(pix: fitz.Pixmap, white_thr: int = 245, dark_thr: int = 30,
                         padding: int = 25, margin_ratio: float = 0.01) -> fitz.Pixmap:
    """이미지 위/아래의 빈공간(흰색)·검은 띠를 모두 잘라낸다.

    - "콘텐츠 행" = 가운데 영역에 dark_thr ≤ 픽셀 < white_thr 인 픽셀이 있는 행.
      → 검은 띠(거의 전 픽셀이 dark_thr 미만)와 흰 빈공간(거의 전 픽셀이 white_thr 이상)
      을 모두 비콘텐츠로 본다. 점선 답안 박스는 픽셀 분포가 회색/검정이므로 콘텐츠로 인정.
    - 또한 페이지 너비의 절반 이상이 dark_thr 미만(=검은 띠)인 행은 비콘텐츠로 본다.
    - 위에서 첫 콘텐츠 행 ~ 아래에서 마지막 콘텐츠 행 + padding 만 보존.
    """
    if pix.n < 3:
        return pix
    samples = bytes(pix.samples)
    w = pix.width
    h = pix.height
    n = pix.n
    stride = pix.stride
    x_lo = int(w * margin_ratio)
    x_hi = int(w * (1 - margin_ratio))
    if x_hi <= x_lo:
        return pix
    step = max(1, (x_hi - x_lo) // 120)

    def is_content_row(y: int) -> bool:
        row_off = y * stride
        normal = 0
        dark = 0
        sampled = 0
        for x in range(x_lo, x_hi, step):
            off = row_off + x * n
            r, g, b = samples[off], samples[off + 1], samples[off + 2]
            avg = (r + g + b) // 3
            sampled += 1
            if avg < dark_thr:
                dark += 1
            elif avg < white_thr:
                normal += 1
        if sampled == 0:
            return False
        # 검은 띠: 샘플의 60% 이상이 dark → 비콘텐츠
        if dark / sampled > 0.6:
            return False
        # 안티에일리어스 회색(`normal`)이 잡히면 당연히 콘텐츠.
        # 흑/백만 있는 희박한 텍스트(예: 옵션 한 줄짜리)는 회색 픽셀이 샘플에 안 걸릴 수 있으므로
        # `dark` 픽셀이 한 점이라도 있으면(검은 띠는 위에서 이미 거름) 콘텐츠로 인정한다.
        return normal > 0 or dark > 0

    first_y = -1
    for y in range(h):
        if is_content_row(y):
            first_y = y
            break
    if first_y < 0:
        return pix

    last_y = -1
    for y in range(h - 1, -1, -1):
        if is_content_row(y):
            last_y = y
            break
    if last_y < 0:
        return pix

    top = max(0, first_y - padding)
    bottom = min(h, last_y + 1 + padding)
    if top == 0 and bottom == h:
        return pix
    if bottom - top < 2:
        return pix

    new_h = bottom - top
    new_samples = samples[top * stride : bottom * stride]
    return fitz.Pixmap(pix.colorspace, w, new_h, new_samples, False)


def render_anchor_to_png(doc: fitz.Document, layouts: list[PageLayout],
                          start: Anchor, end: Anchor | None, dpi: int) -> bytes:
    clips = slice_rects_for(doc, start, end, layouts)
    pixmaps: list[fitz.Pixmap] = []
    for pi, rect in clips:
        if rect.height <= 1 or rect.width <= 1:
            continue
        pixmaps.append(render_clip(doc[pi], rect, dpi))
    if not pixmaps:
        raise RuntimeError("빈 영역")
    combined = stack_pixmaps_vertically(pixmaps)
    combined = trim_top_and_bottom(combined)
    return combined.tobytes("png")


# ---------------------------------------------------------------------------
# PDF 처리
# ---------------------------------------------------------------------------
def process_pdf(pdf_path: Path, output_root: Path, dpi: int, max_num: int,
                review_root: Path) -> tuple[int, str, list[str]]:
    """PDF 한 개를 처리해서 (저장된 이미지 수, 모드, 경고들) 반환."""
    _reset_page_cache()  # PDF 별로 페이지 캐시 초기화
    warnings: list[str] = []
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        return 0, "?", [f"열기 실패: {e}"]

    is_essay = detect_essay_mode(doc)
    mode = "서술형" if is_essay else "객관식"
    layouts = [detect_columns(p) for p in doc]

    top_anchors = find_top_anchors(doc, layouts, max_num)

    if not top_anchors:
        # 인식 실패 → 페이지 덤프
        rdir = review_root / pdf_path.stem
        rdir.mkdir(parents=True, exist_ok=True)
        for p in doc:
            p.get_pixmap(dpi=dpi, alpha=False).save(str(rdir / f"page_{p.number + 1:02d}.png"))
        warnings.append("문제 번호 인식 실패 — _검토필요/ 에 페이지 덤프")
        doc.close()
        return 0, mode, warnings

    # 누락 검사
    expected = set(range(1, top_anchors[-1].number + 1))
    found = {a.number for a in top_anchors}
    missing = sorted(expected - found)
    if missing:
        warnings.append(f"누락 번호: {missing}")

    out_dir = output_root / pdf_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0

    def write(name: str, data: bytes):
        (out_dir / name).write_bytes(data)

    for i, top in enumerate(top_anchors):
        next_top = top_anchors[i + 1] if i + 1 < len(top_anchors) else None

        if not is_essay:
            try:
                png = render_anchor_to_png(doc, layouts, top, next_top, dpi)
                write(f"{pdf_path.stem} {top.number}번.png", png)
                saved += 1
            except Exception as e:
                warnings.append(f"{top.number}번 렌더 실패: {e}")
            continue

        subs = find_sub_anchors_for(doc, layouts, top, next_top)
        if not subs:
            try:
                png = render_anchor_to_png(doc, layouts, top, next_top, dpi)
                write(f"{pdf_path.stem} {top.number}번.png", png)
                saved += 1
            except Exception as e:
                warnings.append(f"{top.number}번 렌더 실패: {e}")
            continue

        first = subs[0]
        head = Anchor(
            number=top.number, sub=first.sub, kind="sub",
            page_index=top.page_index, column=top.column,
            x=first.x, y=top.y,
        )
        ordered = [head] + subs[1:]

        # 페이지를 넘어가는 sub 사이에 "다음 sub 의 intro 본문" 이 있으면
        # 해당 sub 앵커를 그 본문 시작으로 당겨, 직전 sub 클립이 잘못 흡수하지 않도록 한다.
        # 재배치 *전* 의 원위치를 기록해 두고, prev 가 case-1 으로 자기 페이지의 intro 로
        # 당겨진 상태일 때 case-1 스캔이 prev 자신의 intro 영역을 다시 cur 후보로
        # 잡지 않도록 prev_original_y 로 하한을 끌어올린다.
        original_pos = [(a.page_index, a.y) for a in ordered]
        for j in range(1, len(ordered)):
            prev = ordered[j - 1]
            cur = ordered[j]
            # j==1 일 때 prev 는 head(.y=top.y) 라서 첫 sub 의 실제 위치는 first.y.
            # 이후엔 prev.y 자체가 prev 의 시작이므로 추가 정보 불필요.
            prev_content_y = first.y if j == 1 else None
            # prev 가 자기 원래 페이지에 그대로 있을 때만 prev_original_y 가 의미 있음
            # (cross-page case-1 으로 다른 페이지에 가 있다면 그 페이지에서의 원위치는 없음).
            prev_orig_pi, prev_orig_y = original_pos[j - 1]
            prev_original_y = prev_orig_y if prev.page_index == prev_orig_pi else None
            co = find_carry_over_start(
                doc, layouts, prev, cur,
                prev_content_y=prev_content_y,
                prev_original_y=prev_original_y,
            )
            if co is None:
                continue
            ordered[j] = Anchor(
                number=cur.number, sub=cur.sub, kind=cur.kind,
                page_index=co[0], column=cur.column,
                x=cur.x, y=co[1],
            )

        for j, sub in enumerate(ordered):
            sub_end = ordered[j + 1] if j + 1 < len(ordered) else next_top
            try:
                png = render_anchor_to_png(doc, layouts, sub, sub_end, dpi)
                write(f"{pdf_path.stem} {top.number}번 {sub.sub}.png", png)
                saved += 1
            except Exception as e:
                warnings.append(f"{top.number}번 {sub.sub} 렌더 실패: {e}")

    doc.close()
    return saved, mode, warnings


# ---------------------------------------------------------------------------
# 기존 출력 폴더 정리
# ---------------------------------------------------------------------------
def clean_old_layout(project_root: Path) -> int:
    """`{N}번_모음` 폴더들을 제거. 제거된 개수 반환."""
    removed = 0
    for d in project_root.iterdir():
        if d.is_dir() and re.match(r"\d+번_모음$", d.name):
            shutil.rmtree(d, ignore_errors=True)
            removed += 1
    return removed


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="모의고사 PDF에서 문제별 PNG 추출")
    parser.add_argument("--input", default="input")
    parser.add_argument("--output", default="output")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--max", type=int, default=45)
    parser.add_argument("--clean", action="store_true",
                        help="기존 '{N}번_모음' 폴더 삭제")
    args = parser.parse_args()

    project_root = Path(".").resolve()
    input_dir = Path(args.input).resolve()
    output_root = Path(args.output).resolve()
    review_root = output_root / "_검토필요"

    if args.clean:
        n = clean_old_layout(project_root)
        if n:
            print(f"기존 폴더 {n}개 정리")

    if not input_dir.exists():
        input_dir.mkdir(parents=True, exist_ok=True)
        print(f"입력 폴더 생성: {input_dir}")
        print("PDF를 넣고 다시 실행해주세요.")
        return 0

    pdfs = sorted(input_dir.glob("*.pdf"))
    if not pdfs:
        print(f"'{input_dir}' 안에 PDF가 없어요.")
        return 0

    output_root.mkdir(parents=True, exist_ok=True)

    print(f"PDF {len(pdfs)}개 처리 시작 (DPI {args.dpi})")
    print("-" * 60)

    total = 0
    for pdf in pdfs:
        print(f"[{pdf.name}] 처리 중...")
        saved, mode, warns = process_pdf(pdf, output_root, args.dpi, args.max, review_root)
        print(f"  → 모드: {mode}, {saved}개 이미지 → {pdf.stem}/")
        for w in warns:
            print(f"  ⚠ {w}")
        total += saved

    print("-" * 60)
    print(f"처리 완료: PDF {len(pdfs)}개, 총 {total}개 이미지")
    print(f"결과 위치: {output_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
