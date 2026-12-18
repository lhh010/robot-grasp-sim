"""Interactive clutter table. Rendering is hidden in smoke-test mode."""
import time

import glfw
import mujoco as mj
import numpy as np

from robot_grasp.clutter.clutter_env import Table
from robot_grasp.core.lab_view import Display
from robot_grasp.vision.rgbd import HEIGHT, WIDTH
from robot_grasp.vision.vision_lab import thumbnails


def reset_camera(cam, overhead=False):
    cam.lookat[:] = [.45,0,.04] if overhead else [.39,0,.20]
    cam.azimuth,cam.elevation,cam.distance = (90,-89.9,1.12) if overhead else (135,-42,1.45)


def drag_camera(cam, dx, dy, height, pan=False):
    if pan:
        a,e = np.radians([cam.azimuth,cam.elevation])
        right = np.array([np.sin(a),-np.cos(a),0])
        up = np.array([-np.sin(e)*np.cos(a),-np.sin(e)*np.sin(a),np.cos(e)])
        cam.lookat[:] += (dy*up-dx*right)*cam.distance/max(1,height)
    else:
        cam.azimuth = (cam.azimuth-.3*dx)%360
        cam.elevation = np.clip(cam.elevation-.3*dy,-89.9,0)


def zoom_camera(cam, steps):
    cam.distance = np.clip(cam.distance*.9**np.clip(steps,-40,40),.28,3.)


def show(seed, order, fault, smoke=False, household=None):
    if not glfw.init():
        raise RuntimeError("GLFW unavailable")
    display = renderer = None
    try:
        glfw.window_hint(glfw.VISIBLE, not smoke)
        window = glfw.create_window(1200,760,"Panda | Table clearing",None,None)
        if not window:
            raise RuntimeError("OpenGL unavailable")
        env = Table(household)
        renderer = mj.Renderer(env.m,HEIGHT,WIDTH)
        glfw.make_context_current(window)
        glfw.swap_interval(0 if smoke else 1)
        display = Display(env)
        reset_camera(display.cam)
        action = None
        cursor = None

        def mouse(win,button,event,mods):
            nonlocal cursor
            cursor = glfw.get_cursor_pos(win) if event==glfw.PRESS else None

        def move(win,x,y):
            nonlocal cursor
            if cursor is None:
                return
            pan = glfw.get_mouse_button(win,glfw.MOUSE_BUTTON_RIGHT)==glfw.PRESS
            if pan or glfw.get_mouse_button(win,glfw.MOUSE_BUTTON_LEFT)==glfw.PRESS:
                drag_camera(display.cam,x-cursor[0],y-cursor[1],glfw.get_window_size(win)[1],pan)
            cursor = x,y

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
            elif code in (glfw.KEY_C,glfw.KEY_V):
                reset_camera(display.cam,code==glfw.KEY_V)
            elif code == glfw.KEY_G and action is None:
                if env.score:
                    reset()
                action = env.run_table(renderer, scan)
            elif code in (glfw.KEY_R, glfw.KEY_N, glfw.KEY_F) or glfw.KEY_1 <= code <= glfw.KEY_7:
                if code == glfw.KEY_N:
                    seed += 1
                elif code == glfw.KEY_F:
                    fault = not fault
                elif glfw.KEY_1 <= code <= glfw.KEY_7:
                    order = ("plan","nearest","push","joint","risk","active","adaptive")[code-glfw.KEY_1]
                reset()

        reset()
        glfw.set_key_callback(window,key)
        glfw.set_mouse_button_callback(window,mouse)
        glfw.set_cursor_pos_callback(window,move)
        glfw.set_scroll_callback(window,lambda win,x,y: zoom_camera(display.cam,y))
        if smoke:
            drag_camera(display.cam,45,20,760)
            drag_camera(display.cam,20,10,760,True)
            zoom_camera(display.cam,2)
            display.draw(1200,760)
            for code in (glfw.KEY_V,glfw.KEY_C):
                key(window,code,0,glfw.PRESS,0)
                display.draw(1200,760)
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
