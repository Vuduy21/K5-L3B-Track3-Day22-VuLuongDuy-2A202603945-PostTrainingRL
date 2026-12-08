"""Build default GRPO and DAPO trainer configuration."""

from pathlib import Path

from rlvr.evidence import read_json

_PROFILE_FIELDS = Path(__file__).resolve().parents[1] / "tests/fixtures/cp3/profile_fields.json"
_NAMES = ("grpo", "dapo")
# GRPO: clip đối xứng, gộp loss theo completion, giữ completion bị cắt.
# DAPO: Clip-Higher (eps_high 0.28), gộp theo token, loại completion bị cắt khỏi loss.
_SPECIFIC = {
    "grpo": {"loss_type": "grpo", "epsilon": 0.2, "epsilon_high": 0.2,
             "mask_truncated_completions": False},
    "dapo": {"loss_type": "dapo", "epsilon": 0.2, "epsilon_high": 0.28,
             "mask_truncated_completions": True},
}
_REWARDS = {
    "grpo": ["correctness_reward", "format_reward"],
    "dapo": ["correctness_reward", "format_reward", "overlong_penalty"],
}


def build_profile(name: str, out_dir: str, seed: int = 22) -> dict:
    """Trả dict mới chứa đúng kwargs GRPOConfig, xem slide 80–81.

    name là grpo hoặc dapo, out_dir là str khác rỗng và seed là int
    không âm (không nhận bool). Ngoài miền gây ValueError. Gán output_dir
    và seed theo đối số.

    Khóa hạ tầng chung (batch, sinh, optimizer, logging, template) lấy đúng
    tên và giá trị trong tests/fixtures/cp3/profile_fields.json; giữ
    fp16=False, bf16=False vì runner đặt precision và reward_weights sau.
    Batch sinh mỗi bước phải chia hết cho num_generations.

    Phần bạn tự quyết, mỗi profile đều phải có đủ bốn khóa:
      loss_type                   cách gộp loss của profile, dùng giá trị TRL
                                  khớp với aggregate_loss ở CP2
      epsilon, epsilon_high       cận clip dưới và trên; GRPO clip đối xứng,
                                  DAPO dùng Clip-Higher (slide 61 và bài báo DAPO)
      mask_truncated_completions  bool; DAPO loại completion bị cắt khỏi loss
    Tên trường theo GRPOConfig của TRL 1.19.0.
    """
    # Pseudo-code
    # 1. Kiểm tra name, out_dir, seed -> ValueError.
    # 2. config = bản sao các khóa chung trong tests/fixtures/cp3/profile_fields.json
    # 3. Thêm output_dir, seed, fp16=False, bf16=False.
    # 4. Thêm bốn khóa riêng theo name (loss_type, epsilon, epsilon_high,
    #    mask_truncated_completions) theo những gì bạn hiểu về GRPO và DAPO.
    if not isinstance(name, str) or name not in _NAMES:
        raise ValueError("name phải là grpo hoặc dapo")
    if not isinstance(out_dir, str) or not out_dir:
        raise ValueError("out_dir phải là str khác rỗng")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed phải là int không âm")
    config = dict(read_json(_PROFILE_FIELDS))
    config.update(output_dir=out_dir, seed=seed, fp16=False, bf16=False)
    config.update(_SPECIFIC[name])
    total = config["per_device_train_batch_size"] * config["gradient_accumulation_steps"]
    if total % config["num_generations"]:
        raise ValueError("Batch sinh phải chia hết cho num_generations")
    return config


def reward_setup(name: str) -> tuple[list[str], list[float]]:
    """Trả hai list mới gồm tên callback và trọng số, xem slide 64 và 79–81.

    name là grpo hoặc dapo, ngoài miền gây ValueError. Tên callback là tên
    hàm trong rlvr/rewards.py, xếp theo thứ tự khai báo trong tệp đó. GRPO
    chỉ dùng reward kiểm chứng và định dạng; DAPO thêm reward định hình độ
    dài. Trọng số là float, cùng chỉ số với callback, và mọi callback có
    trọng số bằng nhau, 1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra name -> ValueError.
    # 2. names = các callback reward của profile, theo thứ tự trong rlvr/rewards.py
    # 3. return names, [1.0] * len(names)
    if not isinstance(name, str) or name not in _NAMES:
        raise ValueError("name phải là grpo hoặc dapo")
    names = list(_REWARDS[name])
    return names, [1.0] * len(names)
