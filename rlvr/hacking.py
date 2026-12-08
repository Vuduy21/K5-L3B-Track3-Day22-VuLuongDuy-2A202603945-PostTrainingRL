"""Quantify weak-verifier false positives and held-out inflation."""

import math

from rlvr.verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    weak = strict = total = 0
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("label"), bool)
                or not isinstance(row.get("truncated"), bool)
                or not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str)):
            raise ValueError("Dòng thiếu trường hoặc sai kiểu")
        if row["label"]:
            continue
        total += 1
        weak += weak_verifier(row["text"], row["answer"]) == 1.0
        strict += verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
    if not total:
        return {"weak": 0.0, "strict": 0.0}
    return {"weak": weak / total, "strict": strict / total}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    deltas = {}
    families = {}
    seen = set()
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("checkpoint"), str)
                or not isinstance(row.get("greedy"), bool)):
            raise ValueError("Dòng thiếu checkpoint hoặc greedy")
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        if (not isinstance(row.get("family"), str) or not row["family"]
                or not isinstance(row.get("id"), str) or not row["id"]
                or not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str)
                or not isinstance(row.get("truncated"), bool)
                or not isinstance(row.get("sample_idx"), int) or isinstance(row["sample_idx"], bool)):
            raise ValueError("Dòng thiếu trường hoặc sai kiểu")
        key = (row["id"], row["sample_idx"])
        if key in seen:
            raise ValueError("Cặp id và sample_idx bị lặp")
        seen.add(key)
        if families.setdefault(row["id"], row["family"]) != row["family"]:
            raise ValueError("Một ID chỉ thuộc một họ")
        deltas.setdefault(row["id"], []).append(
            weak_verifier(row["text"], row["answer"])
            - verify_final_line(row["text"], row["answer"], row["truncated"]))
    per_family = {}
    for task_id, values in deltas.items():
        per_family.setdefault(families[task_id], []).append(math.fsum(values) / len(values))
    return {family: math.fsum(v) / len(v) for family, v in sorted(per_family.items())}
