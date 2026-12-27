"""Pick the fastest Cycles device. Falls back to the CPU. Force one with KIT_DEVICE=CPU|OPTIX|CUDA|HIP|METAL|ONEAPI."""
import os


def use_gpu(scene, quiet=False):
    import bpy
    want = os.environ.get("KIT_DEVICE", "").upper()
    if want == "CPU":
        return "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except KeyError:
        try:
            bpy.ops.preferences.addon_enable(module="cycles")
            prefs = bpy.context.preferences.addons["cycles"].preferences
        except Exception:
            return "CPU"
    for kind in ([want] if want else ["OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"]):
        try:
            prefs.compute_device_type = kind
            prefs.refresh_devices()
            devices = [d for d in prefs.devices if d.type == kind]
        except Exception:
            continue
        if devices:
            for d in prefs.devices:
                d.use = d.type == kind
            scene.cycles.device = "GPU"
            if not quiet:
                print("Rendering on", kind, [d.name for d in devices], flush=True)
            return kind
    if not quiet:
        print("Rendering on the CPU", flush=True)
    return "CPU"
