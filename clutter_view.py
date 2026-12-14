"""Interactive clutter table. Rendering is hidden in smoke-test mode."""
import time

import glfw
import mujoco as mj
import numpy as np

from clutter_env import Table
from lab_view import Display
from rgbd import HEIGHT, WIDTH
from vision_lab import thumbnails


def show(seed, order, fault, smoke=False):
    if not glfw.init():
        raise RuntimeError("GLFW unavailable")
    display = renderer = None
    try:
        glfw.window_hint(glfw.VISIBLE, not smoke)
        window = glfw.create_window(1200,760,"Panda | Table clearing",None,None)
        if not window:
            raise RuntimeError("OpenGL unavailable")
        env = Table()
        renderer = mj.Renderer(env.m,HEIGHT,WIDTH)
        glfw.make_context_current(window)
        glfw.swap_interval(0 if smoke else 1)
        display = Display(env)
        display.cam.lookat[:] = [.39,0,.20]
        display.cam.elevation = -42
        action = None

        def scan(frame, record):
            glfw.make_context_current(window)
            env.camera_preview = np.ascontiguousarray(np.hstack(thumbnails(*frame))[::-1])
            if record.get("push"):
                env.target_name = record["push"]["target"]
            elif record["candidates"]:
                choice = record["candidates"][0]
                p = record["objects"][choice["index"]]
                env.target_name = p["shape"]
            else:
                env.target_name = None

        def reset():
            nonlocal action
            if action is not None:
                action.close()
            action = None
            env.setup(seed, order, fault)

        def key(win, code, scancode, event, mods):
            nonlocal action, order, seed, fault
            if event != glfw.PRESS:
                return
            if code == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(win,True)
            elif code == glfw.KEY_G and action is None:
                if env.score:
                    reset()
                action = env.run_table(renderer, scan)
            elif code in (glfw.KEY_R, glfw.KEY_N, glfw.KEY_F, glfw.KEY_1, glfw.KEY_2, glfw.KEY_3, glfw.KEY_4):
                if code == glfw.KEY_N:
                    seed += 1
                elif code == glfw.KEY_F:
                    fault = not fault
                elif glfw.KEY_1 <= code <= glfw.KEY_4:
                    order = ("plan","nearest","push","joint")[code-glfw.KEY_1]
                reset()

        reset()
        glfw.set_key_callback(window,key)
        if smoke:
            key(window,glfw.KEY_G,0,glfw.PRESS,0)
            for i,_ in enumerate(action):
                if i%180==0 or env.phase=="observe":
                    display.draw(1200,760)
            display.draw(1200,760)
            print(env.score["count"],[s["reason"] for s in env.log])
            if mj.mjr_getError() or not env.scans:
                raise RuntimeError("Viewer smoke test failed")
            return

        while not glfw.window_should_close(window):
            tick = time.monotonic()
            if action is not None:
                try:
                    next(action)
                except StopIteration:
                    print(env.score["count"],[s["reason"] for s in env.log])
                    action = None
            width,height = glfw.get_framebuffer_size(window)
            if width and height:
                display.draw(width,height)
                glfw.swap_buffers(window)
            glfw.wait_events_timeout(max(.001,(.02 if action else .08)-(time.monotonic()-tick)))
    finally:
        if display:
            display.ctx.free()
        if renderer:
            renderer.close()
        glfw.terminate()
