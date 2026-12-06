def validate_build(res, data):
    """Re-check a finished build against every rule. Returns violation list."""
    if not res["ok"]:
        return []
    req = res["requirement"]
    names = {it["category"]: it for it in res["items"]}
    look = lambda key, cat: data[key][data[key]["name"] == names[cat]["name"]].iloc[0]
    cpu, mb, ram = look("cpu", "cpu"), look("mobo", "mobo"), look("ram", "ram")
    psu, case = look("psu", "psu"), look("case", "case")
    v = []
    if cpu["socket"] != mb["socket"]:
        v.append("socket mismatch")
    if not chipset_supports_cpu(mb["chipset_code"], cpu["microarchitecture"], cpu["socket"]):
        v.append("chipset does not support CPU generation")
    if int(ram["ddr"]) != int(mb["ddr"]):
        v.append("DDR generation mismatch")
    if ram["total_gb"] > mb["max_mem"]:
        v.append("RAM exceeds board maximum")
    if ram["n_mod"] > mb["slots"]:
        v.append("more RAM modules than slots")
    if case["type"] not in CASE_SUPPORT[mb["form_factor"]]:
        v.append("board does not fit case")
    if req.compact and case["type"] not in COMPACT_CASES:
        v.append("compact requested but case is not compact")
    if "gpu" in names:
        gpu = look("gpu", "gpu")
        gtdp = gpu["tdp"]
        if req.gpu_brand in ("nvidia", "amd", "intel") and gpu["brand"] != req.gpu_brand:
            v.append("GPU brand preference ignored")
    else:
        gtdp = 0
        if not cpu["has_igpu"]:
            v.append("no GPU and CPU has no integrated graphics")
    if psu["watt"] < psu_required_watts(cpu["tdp"], gtdp):
        v.append("PSU too weak")
    if req.cpu_brand in ("amd", "intel") and cpu["brand"] != req.cpu_brand:
        v.append("CPU brand preference ignored")
    if res["total_myr"] > res["budget_myr"] + 1e-6:
        v.append("over budget")
    if res["total_myr"] >= res["budget_myr"] - 1e-6:
        v.append("total is not strictly below budget")
    if req.ram_gb and int(ram["total_gb"]) < req.ram_gb:
        v.append("less RAM than requested")
    if "ssd" not in names:
        v.append("missing SSD")
    elif req.storage_gb and look("ssd", "ssd")["capacity"] < req.storage_gb:
        v.append("less storage than requested")
    if cpu["needs_cooler"] and "cooler" not in names:
        v.append("missing required CPU cooler")
    # Optional peripherals may be omitted; _pack reports these explicitly.
    return v
