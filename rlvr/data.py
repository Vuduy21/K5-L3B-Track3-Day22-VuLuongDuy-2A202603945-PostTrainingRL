"""Split tasks and calibrate offline group sampling."""

import json
import math
import re

from rlvr.prompting import prompt_hash

_WS = " \t\n\r"
_NUM = re.compile(r"[0-9]+")
_SPLITS = ("train_pool", "dev", "heldout")


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _tokenize(expr: str) -> list:
    tokens, i, n = [], 0, len(expr)
    while i < n:
        ch = expr[i]
        if ch in _WS:
            i += 1
        elif ch in "()+*":
            tokens.append(ch)
            i += 1
        elif ch == "-":
            # Dấu âm ở vị trí một ngôi, liền trước chữ số, thuộc về literal.
            unary = not tokens or tokens[-1] in ("(", "+", "-", "*")
            m = _NUM.match(expr, i + 1)
            if unary and m:
                tokens.append(int(expr[i:m.end()]))
                i = m.end()
            else:
                tokens.append("-")
                i += 1
        else:
            m = _NUM.match(expr, i)
            if not m:
                raise ValueError(f"Ký tự không hợp lệ: {ch!r}")
            tokens.append(int(m.group()))
            i = m.end()
    return tokens


def _check_passrates(passrates: list[dict]) -> list[dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list")
    seen = set()
    for r in passrates:
        if not isinstance(r, dict):
            raise ValueError("Mỗi dòng phải là dict")
        if not isinstance(r.get("id"), str) or not r["id"]:
            raise ValueError("id sai")
        if not isinstance(r.get("family"), str) or not r["family"]:
            raise ValueError("family sai")
        if not _is_int(r.get("c")) or not 0 <= r["c"] <= 8:
            raise ValueError("c sai")
        if "n" in r and (not _is_int(r["n"]) or r["n"] != 8):
            raise ValueError("n phải bằng 8")
        if r["id"] in seen:
            raise ValueError("ID trùng")
        seen.add(r["id"])
    return passrates


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là str")
    tokens = _tokenize(expr)
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def atom():
        nonlocal pos
        tok = peek()
        if _is_int(tok):
            pos += 1
            return str(tok)
        if tok == "(":
            pos += 1
            inner = additive()
            if peek() != ")":
                raise ValueError("Thiếu dấu đóng ngoặc")
            pos += 1
            return inner
        raise ValueError("Cú pháp sai")

    def combine(op, left, right):
        if op in "+*" and right < left:
            left, right = right, left
        return "(" + left + op + right + ")"

    def term():
        nonlocal pos
        node = atom()
        while peek() == "*":
            pos += 1
            node = combine("*", node, atom())
        return node

    def additive():
        nonlocal pos
        node = term()
        while peek() in ("+", "-"):
            op = tokens[pos]
            pos += 1
            node = combine(op, node, term())
        return node

    result = additive()
    if pos != len(tokens):
        raise ValueError("Cú pháp sai")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        for key in ("id", "family"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"Trường {key} sai")
        if not isinstance(row.get("expr"), str):
            raise ValueError("Trường expr sai")
        if not isinstance(row.get("prompt"), list):
            raise ValueError("Trường prompt sai")
        if row.get("split") not in _SPLITS:
            raise ValueError("Trường split sai")
        if row["family"] not in heldout_families and row["split"] == "heldout":
            raise ValueError("Họ ngoài heldout_families không được có split heldout")
    rank = {name: i for i, name in enumerate(("heldout", "dev", "train_pool"))}
    ordered = sorted(rows, key=lambda r: (
        r["id"], rank[r["split"]],
        json.dumps(r, ensure_ascii=False, sort_keys=True)))
    seen_ids, seen_prompts, seen_prints = set(), set(), set()
    out = {name: [] for name in _SPLITS}
    for row in ordered:
        digest = prompt_hash(row["prompt"])
        print_ = expr_fingerprint(row["expr"])
        if row["id"] in seen_ids or digest in seen_prompts or print_ in seen_prints:
            continue
        seen_ids.add(row["id"])
        seen_prompts.add(digest)
        seen_prints.add(print_)
        target = "heldout" if row["family"] in heldout_families else row["split"]
        out[target].append(row)
    return out


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if (isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p)
            or not 0 <= p <= 1):
        raise ValueError("p phải nằm trong [0, 1]")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1")
    if G == 1 or p == 0 or p == 1:
        return 1.0
    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    if not _is_int(n) or n < 0 or not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("Tham số ngoài miền")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool")
    rows = _check_passrates(passrates)
    eligible = sorted((r for r in rows if lo <= r["c"] <= hi),
                      key=lambda r: (abs(r["c"] - 4), r["id"]))
    if len(eligible) < n:
        raise ValueError("Không đủ bài đủ điều kiện")
    if not per_family:
        return [r["id"] for r in eligible[:n]]
    queues = {}
    for r in eligible:
        queues.setdefault(r["family"], []).append(r["id"])
    chosen = []
    while len(chosen) < n:
        for family in sorted(queues):
            if queues[family] and len(chosen) < n:
                chosen.append(queues[family].pop(0))
    return chosen


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    rows = _check_passrates(passrates)
    if not isinstance(ids, list):
        raise ValueError("ids phải là list")
    if len(set(ids)) != len(ids):
        raise ValueError("ID lặp")
    by_id = {r["id"]: r["c"] for r in rows}
    if any(not isinstance(i, str) or i not in by_id for i in ids):
        raise ValueError("ID thiếu")
    if not ids:
        return 0.0
    return sum(zero_std_prob(by_id[i] / 8, G) for i in ids) / len(ids)
