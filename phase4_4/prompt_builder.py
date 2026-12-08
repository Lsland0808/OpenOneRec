from typing import List, Optional

from phase4_4.sid_utils import FastPid2Sid

VIDEO_SYSTEM = "你是一位视频推荐系统专家，擅长捕捉用户的兴趣演变。请根据历史序列推荐后续视频。"
AD_SYSTEM = "你是一个广告点击预测专家，擅长分析用户的观看习惯和广告点击偏好，预测用户的广告兴趣。"
LABEL_PRED_SYSTEM = "你是一个内容推荐专家，擅长分析用户的互动模式，预测用户的内容偏好。"


def format_qwen3_prompt(
    system_prompt: str,
    user_prompt: str,
    enable_thinking: bool,
    assistant_response: Optional[str] = None,
) -> str:
    """Exact Qwen3 soft-switch format matching OpenOneRec qwen3_soft_switch.jinja2."""
    suffix = "/think" if enable_thinking else "/no_think"
    text = (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}{suffix}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    if assistant_response is None:
        if not enable_thinking:
            text += "<think>\n\n</think>\n\n"
        return text
    else:
        if not enable_thinking:
            return f"{text}<think>\n\n</think>\n\n{assistant_response}<|im_end|>\n"
        else:
            return f"{text}{assistant_response}<|im_end|>\n"


def build_video_user_prompt(
    pid2sid: FastPid2Sid,
    hist_pid: List[int],
    hist_longview_mask: Optional[List[int]] = None,
    hist_like_mask: Optional[List[int]] = None,
    hist_not_interested_mask: Optional[List[int]] = None,
    max_hist: int = 60,
    max_neg: int = 10,
) -> str:
    """
    Build native-compatible Video prompt.
    If feedback masks exist (train/val), includes explicit negative-feedback avoidance section
    while preserving the native history sequence for strong zero-shot compatibility.
    """
    hist_sids = pid2sid.pids_to_sid_str_concat(hist_pid, max_len=max_hist)
    parts = [hist_sids]

    if hist_longview_mask is not None and len(hist_longview_mask) == len(hist_pid):
        lv_pids = [p for p, m in zip(hist_pid, hist_longview_mask) if m == 1]
        if lv_pids:
            lv_sids = pid2sid.pids_to_sid_str_concat(lv_pids, max_len=20)
            if lv_sids:
                parts.append(f"用户长播视频：{lv_sids}")

    if hist_not_interested_mask is not None and len(hist_not_interested_mask) == len(hist_pid):
        neg_pids = [p for p, m in zip(hist_pid, hist_not_interested_mask) if m == 1]
        if neg_pids:
            neg_sids = pid2sid.pids_to_sid_str_concat(neg_pids, max_len=max_neg)
            if neg_sids:
                parts.append(f"用户明确不感兴趣的内容（需避开）：{neg_sids}")

    parts.append("推荐后续视频：")
    return "\n".join(parts)


def build_ad_user_prompt(
    pid2sid: FastPid2Sid,
    hist_ad: List[int],
    hist_longview_videos: List[int],
    hist_not_interested_pids: Optional[List[int]] = None,
    max_hist_ad: int = 30,
    max_hist_lv: int = 60,
    max_neg: int = 10,
    drop_longview_for_ad: bool = False,
) -> str:
    """
    Build native-compatible Ad prompt with cross-domain video->ad transfer bridge.
    Set drop_longview_for_ad=True for M5a ablation.
    """
    parts = ["用户的行为历史："]
    if not drop_longview_for_ad and hist_longview_videos:
        lv_sids = pid2sid.pids_to_sid_str_concat(hist_longview_videos, max_len=max_hist_lv)
        if lv_sids:
            parts.append(f"用户感兴趣的视频：{lv_sids}")

    ad_sids = pid2sid.pids_to_sid_str_concat(hist_ad, max_len=max_hist_ad) if hist_ad else ""
    if ad_sids:
        parts.append(f"用户感兴趣的广告视频：{ad_sids}")
    else:
        parts.append("用户感兴趣的广告视频：无历史广告交互（冷启动）")

    if hist_not_interested_pids:
        neg_sids = pid2sid.pids_to_sid_str_concat(hist_not_interested_pids, max_len=max_neg)
        if neg_sids:
            parts.append(f"用户明确不感兴趣的内容（需避开）：{neg_sids}")

    parts.append("根据用户的视频观看和广告点击习惯，推荐用户可能点击的广告视频。")
    return "\n".join(parts)
