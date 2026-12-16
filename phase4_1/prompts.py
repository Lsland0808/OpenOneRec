def feedback(r):
    h = r.hist_primary
    flags = [
        r["hist_" + x]
        for x in ("longview", "like", "follow", "forward", "not_interested")
    ]
    assert all(len(x) == len(h) for x in flags)
    pos, neg = [], []
    for pid, *bits in zip(h, *flags):
        if bits[-1]:
            neg.append(pid)
        elif any(bits):
            pos.append(pid)
    return pos[-20:], neg[-20:]


def prompt(d, p, r, m, tok, raw=None):
    from phase2_2 import engine_utils as e

    hist = list(r.hist_primary)
    aux = list(r.hist_aux)
    system = e.VIDEO_SYSTEM if d == "video" else e.AD_SYSTEM
    cap = 485 if d == "video" else 100
    tag = f"<domain:{d}>\n"
    encode = lambda s: tok.encode(s, add_special_tokens=False)
    if raw is not None:
        system, user = e.extract_native_messages(raw)
    if p < 2:
        if raw is not None:
            s = e.format_qwen3_no_think(system, user)
        elif d == "video":
            s = e.build_native_video_prompt(m, hist, max_hist=485)
        else:
            s = e.build_native_ad_prompt(m, aux, hist, max_lv=100, max_ad=100)
        if p:
            key = "<|im_start|>user\n"
            assert key in s
            s = s.replace(key, key + tag, 1)
        ids = encode(s)
        return e.truncate_prompt_ids_keep_tail(ids, 2560), len(ids) > 2560 or (
            raw is None and (len(hist) > cap or len(aux) > 100)
        )

    def group(name, items, n):
        return f"<{name}>\n{m.pids_to_sid_str_concat(items,max_len=n)}\n</{name}>\n"

    extra = ""
    if p >= 4:
        assert raw is None and d == "video"
        pos, neg = feedback(r)
        extra = group("positive", pos, 20) + group(
            "negative", neg if p == 5 else [], 20
        )
        cap = 430
    if d == "ad":
        tag += group("video_interest", [] if p == 3 else aux, 100)
        task = "预测用户最可能点击的广告。"
    else:
        task = "根据观看历史推荐下一条视频。"
    while cap > 0:
        user = (
            tag + group(d + "_history", hist, cap) + extra + f"<task>\n{task}\n</task>"
        )
        ids = encode(e.format_qwen3_no_think(system, user))
        if len(ids) <= 2560:
            return ids, len(hist) > cap or (d == "ad" and p != 3 and len(aux) > 100)
        cap -= 10
    raise ValueError("prompt overflow")
