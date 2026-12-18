"""One GLFW window, four MuJoCo scenes. No global key hooks."""
import time

import glfw
import mujoco as mj
import numpy as np

from robot_grasp.core.lab import Lab, LIMIT, TARGET, TASKS, load_policy


class Display:
    def __init__(self, lab):
        self.lab = lab
        self.ctx = mj.MjrContext(lab.m, mj.mjtFontScale.mjFONTSCALE_100)
        self.scene = mj.MjvScene(lab.m, maxgeom=1000)
        self.opt = mj.MjvOption()
        self.cam = mj.MjvCamera()
        self.cam.lookat[:] = [.35, 0., .25]
        self.cam.distance = 1.45
        self.cam.azimuth = 135
        self.cam.elevation = -26
        f = self.fig = mj.MjvFigure()
        f.title = "Finger load (N)"
        f.xlabel = "seconds"
        f.flg_extend = 0
        f.flg_legend = 1
        f.range[:] = [[0, 11], [0, 1.1 if lab.delicate else 4.5]]
        f.gridsize[:] = [6, 5]
        f.gridrgb[:] = [.18, .23, .29]
        f.figurergba[:] = [.045, .075, .11, .95]
        f.linewidth = 2
        f.linergb[:3] = [[.1, .85, 1], [1, .73, .18], [1, .23, .35]]
        f.linename[0] = b"Left"
        f.linename[1] = b"Right"
        if lab.delicate:
            f.linename[2] = b"Limit"
            f.linepnt[2] = 2
            f.linedata[2, :4] = [0, LIMIT, 11, LIMIT]

    def draw(self, width, height):
        l = self.lab
        view = mj.MjrRect(0, 0, width, height)
        mj.mjv_updateScene(l.m, l.d, self.opt, None, self.cam, mj.mjtCatBit.mjCAT_ALL, self.scene)
        mj.mjr_render(view, self.scene, self.ctx)
        f = self.fig
        n = min(len(l.history), f.linedata.shape[1]//2)
        f.linepnt[:2] = n
        if n:
            samples = np.asarray(l.history[-n:])
            if hasattr(l, "scans"):
                samples[:, 0] -= samples[0, 0]
            for j in range(2):
                f.linedata[j, :2*n] = samples[:, [0, j+1]].ravel()
        f.range[1, 1] = max(1.1 if l.delicate else 4.5, l.peak_force*1.1)
        mj.mjr_figure(mj.MjrRect(10, 12, int(width*.32), int(height*.32)), f, self.ctx)
        status = l.phase.upper()
        if l.score:
            status = "PASS" if l.score["success"] else "FAIL"
        if l.broken:
            status = "DAMAGED"
        name = "ADAPTIVE HARD" if l.task == "adaptive" and l.hard else l.task.upper()
        info = [f"PANDA   /   {name}   /   {status}",
                f"L  {l.force[0]:.2f} N     R  {l.force[1]:.2f} N",
                f"Peak  {l.peak_force:.2f} N     Gap  {sum(l.d.qpos[7:9])*1000:.1f} mm"]
        if l.delicate:
            limit = getattr(l,"damage_limit",LIMIT)
            f.linedata[2,1:4:2] = limit
            info.append(f"Target  {l.target:.2f} N     Limit  {limit:.2f} N")
        if hasattr(l, "strategy"):
            from robot_grasp.core.elastic import MAX_MM
            info[0] = f"PANDA   /   {l.strategy.upper()}   /   {status}"
            info.append(f"Compression  {l.compression:.2f} mm    Max  {l.max_mm:.2f} / {MAX_MM:g} mm")
            if l.slip is not None:
                info.append(f"Probe slip  {l.slip:.2f} mm")
            if l.actions:
                info.append("Targets (N)    " + "  >  ".join(f"{a:.2f}" for a in l.actions))
            if hasattr(l, "trace"):
                info.append(f"Shear  {l.shear:.2f} N    Down  {l.push:.2f} N")
                if l.trace:
                    info.append(f"COM shift  {l.trace[-1][7]:+.2f} mm    Drift  {l.trace[-1][6]:+.2f} mm")
            if hasattr(l, "packets"):
                _, scale, delay, smooth = l.settings
                info.append(f"Noise x{scale:g}   Delay {50*delay} ms   Filter {'ON' if smooth else 'OFF'}")
                packet = l.packets[-1] if l.packets else None
                if packet is not None:
                    info.append(f"Sensor L {packet[0]:.2f}   R {packet[1]:.2f}   Shear {packet[2]:.2f} N")
                elif l.phase == "carry":
                    info.append("Waiting for first sensor packet")
            if l.lost:
                info.append("Grip lost")
            if l.score:
                info.append(f"{l.mass*1000:.1f} g    k {l.spring:.0f} N/m    friction {l.mu:.2f}")
            if hasattr(l, "vision_mode"):
                p = l.plan_input
                info.append(f"{l.vision_mode.upper()}   {p.shape}   yaw {p.yaw:+.2f} deg")
                info.append(f"X {p.x*1000:.1f}   Y {p.y*1000:.1f}   top {p.top*1000:.1f} mm")
                if l.camera_preview is not None and width >= 720 and height >= 510:
                    mj.mjr_drawPixels(l.camera_preview.ravel(), None, mj.MjrRect(width-396, 12, 384, 160), self.ctx)
        elif l.slip is not None:
            info.append(f"Probe slip  {l.slip:.2f} mm")
            info.append("ML decision   " + ("INCREASE" if l.target > TARGET else "HOLD"))
        if l.task == "rotate":
            info.append(f"Yaw  {l.yaw:.1f} to 30 deg     Tilt peak  {l.tilt:.1f} deg")
        if l.score and "error_mm" in l.score:
            info.append(f"Error  {l.score['error_mm']:.2f} mm   /   {l.score['angle_error_deg']:.2f} deg")
        if hasattr(l, "scans"):
            info[0] = f"PANDA   /   {l.order.upper()}   /   {status}"
            info.insert(1, f"Scan {len(l.scans)}    Target {(l.target_name or '-').upper()}    Sorted {len(l.delivered)}/3")
            if l.log:
                info.append("Last   "+l.log[-1]["target"]+"   "+l.log[-1]["reason"])
            if l.scans and l.scans[-1].get("push"):
                plan = l.scans[-1]["push"]
                info.append(f"Push {plan['mm']} mm    Expected targets {plan['predicted']}")
            if l.scans and "forecast" in l.scans[-1]:
                scan = l.scans[-1]
                est = scan.get("after_probe",scan["forecast"])
                info.append(f"Est. success {est['success']:.0%}   Damage {est['damage']:.0%}   {est['seconds']:.1f} s")
                if "material" in est:
                    mass,mu,k = est["material"]
                    info.append(f"Est. {mass*1000:.0f} g   mu {mu:.2f}   k {k:.0f} N/m   dF {est['offset']:+.3f} N")
                if "before_close" in scan:
                    pre = scan["before_close"]
                    info.append(f"Touch   k {pre['material'][2]:.0f} N/m   Damage {pre['damage']:.1%}   Cap {pre['cap']:.2f} N")
                if "exploration" in scan:
                    exp = scan["exploration"]
                    info.append("Probe targets (N)   "+(" > ".join(f"{p:.2f}" for p in exp["targets"])
                                or "skip"))
            if l.scans and width >= 760 and height >= 500:
                mj.mjr_drawPixels(l.camera_preview.ravel(), None, mj.MjrRect(width-396,12,384,160), self.ctx)
        mj.mjr_overlay(0, 0, view, "\n".join(info), "", self.ctx)
        menu = "1  Cube\n2  Rotate\n3  Fragile\n4  Adaptive ML\n\nG  Run / new sample\nR  Reset     Esc  Exit"
        if hasattr(l, "strategy"):
            mode = "HARD" if l.hard else "NORMAL"
            menu = (f"{mode}   /   {l.sample}\n1  Fixed\n2  High\n3  Tree\n4  PPO"
                    "\n\nG  Run / replay\nN  Next sample\nR  Reset     Esc  Exit")
            if hasattr(l, "trace"):
                menu = (f"{mode}  {l.sample}  /  {l.scene.upper()}\n1  PPO\n2  Feedback PPO"
                        "\n\nG  Run / replay\nN  Next sample\nR  Reset     Esc  Exit")
            if hasattr(l, "packets"):
                menu = (f"{mode}  {l.sample}  /  {l.scene.upper()}\n1  Feedback PPO\n2  Filtered PPO"
                        "\n3  Robust PPO\n\nG  Run / replay\nN  Next sample\nR  Reset     Esc  Exit")
            if hasattr(l, "vision_mode"):
                menu = (f"{mode}  {l.sample}\n1  Ground truth\n2  RGB-D\n3  Camera offset"
                        "\n\nG  Run / replay\nN  Next sample\nR  Reset     Esc  Exit")
        if hasattr(l, "scans"):
            menu = (f"CLUTTER   {l.seed}\n1  Clearance    2  Nearest\n3  Push + pick    4  Joint PPO"
                    "\n5  Risk PPO    6  Active touch\n7  Adaptive touch\nLMB Orbit   RMB Pan   Wheel Zoom\nV  Top    C  Reset view"
                    f"\nF  First miss  {'ON' if l.miss_once else 'OFF'}"
                    "\nG  Run / replay\nN  New layout\nR  Reset     Esc  Exit")
        mj.mjr_overlay(0, 1, view, menu, "", self.ctx)


def show(task, seed, target, smoke=False, hard=False, elastic=False, scene=None, profile=None,
         vision=None):
    renderer = None
    choices = TASKS
    if elastic:
        from robot_grasp.core.elastic import Elastic, POLICIES
        from robot_grasp.core.train_ppo import load_actor
        choices = POLICIES
        if scene:
            from robot_grasp.tactile.tactile import Carry, load_feedback
            choices = ("ppo", "feedback")
        if profile:
            from robot_grasp.tactile.sensor_lab import configure, POLICIES as sensor_choices
            from robot_grasp.tactile.sensors import SensorCarry, network
            choices = sensor_choices
        if vision:
            from robot_grasp.vision.vision_env import VisionCell, capture
            from robot_grasp.vision.vision_lab import MODES, thumbnails
            from robot_grasp.vision.rgbd import HEIGHT, WIDTH, infer, load_model
            choices = MODES
            classifier = load_model()
    if not glfw.init():
        raise RuntimeError("GLFW initialization failed")
    display = None
    try:
        if smoke:
            glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        window = glfw.create_window(1200, 760, "Panda | Precision Lab", None, None)
        if not window:
            raise RuntimeError("OpenGL window unavailable")
        glfw.make_context_current(window)
        glfw.swap_interval(0 if smoke else 1)
        rng = np.random.default_rng(seed)
        run = None

        def reset():
            nonlocal run
            run = None
            lab = display.lab
            if elastic:
                lab.sample = seed
                if vision:
                    lab.setup(seed, hard, shifted=lab.vision_mode == "shifted")
                    lab.camera_preview = None
                    if lab.vision_mode == "truth":
                        lab.command(lab.truth())
                    else:
                        try:
                            frame = capture(renderer, lab, seed)
                        finally:
                            glfw.make_context_current(window)
                        lab.command(infer(*frame, classifier))
                        lab.camera_preview = np.ascontiguousarray(np.hstack(thumbnails(*frame))[::-1])
                    return
                if profile:
                    configure(lab, seed, profile, lab.strategy)
                lab.prepare(np.random.default_rng(seed))
                return
            lab.prepare(rng, TARGET if lab.task == "adaptive" else target,
                        load_policy() if lab.task == "adaptive" else None)

        def select(name):
            nonlocal display, renderer
            if vision:
                if display is None:
                    lab = VisionCell(vision)
                    renderer = mj.Renderer(lab.m, HEIGHT, WIDTH)
                    glfw.make_context_current(window)
                    display = Display(lab)
                display.lab.vision_mode = name
                reset()
                return
            if display:
                display.ctx.free()
                display = None
            if elastic:
                if profile:
                    lab = SensorCarry(hard, scene)
                else:
                    lab = Carry(hard, scene) if scene else Elastic(hard)
                lab.strategy = name
                if name == "robust":
                    net = network()
                    lab.feedback = lambda x: net.forward(x)[0]
                elif name in ("feedback", "filtered"):
                    lab.feedback = load_feedback()
                elif name == "ppo" and not scene:
                    lab.actor = load_actor()
                display = Display(lab)
            else:
                display = Display(Lab(name, hard))
            reset()

        def key(win, code, scancode, action, mods):
            nonlocal run, seed
            if action != glfw.PRESS:
                return
            if glfw.KEY_1 <= code < glfw.KEY_1+len(choices):
                select(choices[code-glfw.KEY_1])
            elif elastic and code == glfw.KEY_N:
                seed += 1
                reset()
            elif code == glfw.KEY_R:
                reset()
            elif code == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(win, True)
            elif code == glfw.KEY_G and run is None:
                if display.lab.score:
                    reset()
                run = display.lab.run()

        cursor = None

        def orbit(win, x, y):
            nonlocal cursor
            if cursor and display and glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_LEFT):
                cam = display.cam
                cam.azimuth -= (x-cursor[0])*.3
                cam.elevation = np.clip(cam.elevation-(y-cursor[1])*.3, -89, 0)
            cursor = x, y

        def zoom(win, dx, dy):
            if display:
                display.cam.distance = np.clip(display.cam.distance*.9**dy, .35, 3)

        glfw.set_cursor_pos_callback(window, orbit)
        glfw.set_scroll_callback(window, zoom)
        glfw.set_key_callback(window, key)
        if smoke:
            for i in range(len(choices)):
                key(window, glfw.KEY_1+i, 0, glfw.PRESS, 0)
                key(window, glfw.KEY_G, 0, glfw.PRESS, 0)
                for j, _ in enumerate(run):
                    if j in (0, 250):
                        display.draw(1200, 760)
                display.draw(1200, 760)
                print({k: v for k, v in display.lab.score.items() if k != "trace"}, flush=True)
                if (not elastic and not display.lab.score["success"]) or mj.mjr_getError():
                    raise RuntimeError("Simulation or GL check failed")
            return

        select(task)
        while not glfw.window_should_close(window):
            tick = time.monotonic()
            if run is not None:
                try:
                    next(run)
                except StopIteration:
                    print(display.lab.score, flush=True)
                    run = None
            width, height = glfw.get_framebuffer_size(window)
            if width and height:
                display.draw(width, height)
                glfw.swap_buffers(window)
            glfw.wait_events_timeout(max(.001, (.02 if run else .08) - (time.monotonic()-tick)))
    finally:
        if display:
            display.ctx.free()
        if renderer:
            renderer.close()
        glfw.terminate()
