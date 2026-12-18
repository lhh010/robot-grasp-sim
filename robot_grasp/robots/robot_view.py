"""Interactive robot and object selector. --smoke uses an invisible GLFW window."""
import argparse
import base64
from pathlib import Path
import time

import glfw
import mujoco as mj
import numpy as np

from robot_grasp.clutter.clutter_view import drag_camera, zoom_camera
from robot_grasp.robots.robot_bench import ARMS, ITEMS, Trial

from robot_grasp.robots.transfer_ppo import GRIPS, MODES, choose, load_models

ROBOTS = tuple(ARMS)


class Session:
    def __init__(self,robot,item,seed,continuous=False,mode="rule",noisy=False):
        self.mode,self.models = mode,None
        self.seed,self.noisy = seed,noisy
        self.continuous = continuous
        self.continuous_models = None
        if continuous:
            from robot_grasp.robots.continuous_transfer import OUT
            with np.load(OUT/"actors.npz",allow_pickle=False) as f:
                self.continuous_models = dict(f)
        self.paused,self.action = False,None
        self.switch(robot,item)

    def modes(self):
        if not self.continuous:
            return MODES
        return MODES + (("zero","adapt_5","adapt_15") if self.env.robot=="so101"
                        else ("source_heldout",))

    def switch(self,robot,item):
        if self.continuous:
            from robot_grasp.robots.continuous_control import ContinuousTrial
            self.env = ContinuousTrial(robot,item)
        else:
            self.env = Trial(robot,item)
        if self.mode not in self.modes():
            self.mode = "zero" if robot=="so101" else "source_heldout"
        self.reset()

    def reset(self):
        if self.action is not None:
            self.action.close()
        self.action,self.paused = None,False
        self.env.reset(self.seed,self.noisy)
        if self.mode not in MODES:
            from robot_grasp.robots.continuous_control import decode
            from robot_grasp.robots.continuous_transfer import context,infer
            obs = self.env.observe()
            ctx = context(self.env.robot,self.env.item,obs["pick_xy_m"],obs["yaw_deg"])
            self.parameters = infer(ctx,self.continuous_models,self.mode)
            self.grip = decode(self.parameters)[2]
            return
        if self.mode!="rule" and self.models is None:
            self.models = load_models()
        self.grip = GRIPS[choose(self.env,self.mode,self.models)]

    def play(self):
        self.reset()
        grip = self.grip
        print(self.mode,grip,"N",flush=True)
        if self.mode not in MODES:
            self.action = self.env.run_policy(self.parameters)
        else:
            # Baselines use the exact v0.20 planner/controller even in the v0.21 viewer.
            if self.continuous:
                from robot_grasp.robots.continuous_control import decode,DEFAULT
                self.env.action = decode(DEFAULT)
                self.env.feedback = False
            self.action = self.env.run(grip)

    def step(self):
        if self.action is not None and not self.paused:
            try:
                next(self.action)
            except StopIteration:
                self.action = None
                print(self.env.score,flush=True)


class Window:
    def __init__(self,win,session):
        self.win,self.s = win,session
        self.ctx = self.cursor = None
        self.cam = mj.MjvCamera()
        self.camera()
        self.opt = mj.MjvOption()
        self.buttons = []
        self.load()
        glfw.set_key_callback(win,self.key)
        glfw.set_mouse_button_callback(win,self.mouse)
        glfw.set_cursor_pos_callback(win,self.move)
        glfw.set_scroll_callback(win,lambda w,x,y:zoom_camera(self.cam,y))

    def camera(self,top=False):
        self.follow = False
        self.cam.lookat[:] = [.23,0,.255] if not top else [.33,0,.02]
        self.cam.azimuth,self.cam.elevation,self.cam.distance = (90,-89.9,1.35) if top else (118,-23,1.55)

    def load(self):
        if self.ctx is not None:
            self.ctx.free()
        m = self.s.env.m
        self.scene = mj.MjvScene(m,maxgeom=1500)
        self.ctx = mj.MjrContext(m,mj.mjtFontScale.mjFONTSCALE_150)

    def key(self,win,key,scancode=0,action=glfw.PRESS,mods=0):
        if action!=glfw.PRESS:
            return
        s,e = self.s,self.s.env
        if key==glfw.KEY_ESCAPE:
            glfw.set_window_should_close(win,True)
        elif glfw.KEY_1<=key<glfw.KEY_1+len(ROBOTS):
            s.switch(ROBOTS[key-glfw.KEY_1],e.item)
            self.load()
        elif key in (glfw.KEY_LEFT,glfw.KEY_RIGHT,glfw.KEY_TAB):
            i = (ITEMS.index(e.item)+(-1 if key==glfw.KEY_LEFT else 1))%len(ITEMS)
            s.switch(e.robot,ITEMS[i])
            self.load()
        elif key==glfw.KEY_P:
            modes = s.modes()
            s.mode = modes[(modes.index(s.mode)+1)%len(modes)]
            s.reset()
        elif key==glfw.KEY_G:
            s.play()
        elif key==glfw.KEY_SPACE and s.action is not None:
            s.paused = not s.paused
        elif key in (glfw.KEY_R,glfw.KEY_N,glfw.KEY_E):
            if key==glfw.KEY_N:
                s.seed += 1
            if key==glfw.KEY_E:
                s.noisy = not s.noisy
            s.reset()
        elif key in (glfw.KEY_C,glfw.KEY_V):
            self.camera(key==glfw.KEY_V)
        elif key==glfw.KEY_F:
            if self.follow:
                self.camera()
            else:
                self.follow = True
                self.cam.azimuth,self.cam.elevation,self.cam.distance = 155,-19,.37

    def mouse(self,win,button,event,mods):
        self.cursor = None
        if event!=glfw.PRESS:
            return
        x,y = glfw.get_cursor_pos(win)
        w,h = glfw.get_window_size(win)
        fw,fh = glfw.get_framebuffer_size(win)
        if button==glfw.MOUSE_BUTTON_LEFT and w*h:
            for rect,key in self.buttons:
                if (rect.left<=x*fw/w<rect.left+rect.width and
                        rect.bottom<=(h-y)*fh/h<rect.bottom+rect.height):
                    self.key(win,key)
                    return
        self.cursor = x,y

    def move(self,win,x,y):
        if self.cursor is not None:
            pan = glfw.get_mouse_button(win,glfw.MOUSE_BUTTON_RIGHT)==glfw.PRESS
            drag_camera(self.cam,x-self.cursor[0],y-self.cursor[1],glfw.get_window_size(win)[1],pan)
            self.cursor = x,y

    def draw(self):
        w,h = glfw.get_framebuffer_size(self.win)
        if not w or not h:
            return
        s,e = self.s,self.s.env
        if self.follow:
            self.cam.lookat[:] = e.d.xpos[e.body]+[0,0,.035]
        view = mj.MjrRect(0,0,w,h)
        mj.mjv_updateScene(e.m,e.d,self.opt,None,self.cam,mj.mjtCatBit.mjCAT_ALL,self.scene)
        mj.mjr_render(view,self.scene,self.ctx)
        self.buttons.clear()

        def label(x,y,width,txt,key=None,active=False):
            rect = mj.MjrRect(x,y,width,36)
            color = (.05,.48,.49) if active else (.08,.13,.19)
            mj.mjr_label(rect,mj.mjtFont.mjFONT_NORMAL,txt,*color,.96,.94,.98,1.,self.ctx)
            if key is not None:
                self.buttons.append((rect,key))

        width = min(148,(w-340)//len(ROBOTS))
        for i,robot in enumerate(ROBOTS):
            title = "WX250S" if robot=="wx250s" else ARMS[robot].label
            label(12+i*(width+4),h-48,width,f"{i+1}  {title}",
                  glfw.KEY_1+i,robot==e.robot)
        label(w-302,h-48,44,"<",glfw.KEY_LEFT)
        label(w-254,h-48,194,e.item.upper(),glfw.KEY_TAB)
        label(w-56,h-48,44,">",glfw.KEY_RIGHT)
        status = "PAUSED" if s.paused else (e.score["reason"] if e.score else e.phase).upper()
        label(12,h-89,178,status,active=bool(e.score and e.score["success"]))
        grip = e.control if s.mode not in MODES and s.action else s.grip
        label(438,h-89,150,f"{grip:.3f} N")
        label(w-302,h-89,290,f"E   {'Pose error' if s.noisy else 'Known pose'}   /   {s.seed}",glfw.KEY_E,s.noisy)
        label(194,h-89,240,f"P   {s.mode.upper()}",glfw.KEY_P,s.mode!="rule")
        label(12,12,145,"G   Replay" if e.score else "G   Start",glfw.KEY_G,True)
        label(161,12,153,"Space  Play" if s.paused else "Space  Pause",glfw.KEY_SPACE)
        label(318,12,125,"N   Next",glfw.KEY_N)
        label(447,12,125,"R   Reset",glfw.KEY_R)
        label(w-264,12,128,"C   Orbit",glfw.KEY_C)
        label(w-132,12,120,"V   Top",glfw.KEY_V)
        label(w-212,53,200,"F   Follow item",glfw.KEY_F,self.follow)
        label(12,53,500,f"Jaw {e.arm.opening()*1000:.1f} mm     L {e.force[0]:.2f}    R {e.force[1]:.2f}    Peak {e.load:.2f} N")
        if mj.mjr_getError():
            raise RuntimeError("OpenGL rendering failed")
        return view


def smoke(ui,out):
    from robot_grasp.vision.vision_lab import png
    if out:
        out.mkdir(exist_ok=True,parents=True)
    w,s = ui.win,ui.s
    ui.draw()
    ui.key(w,glfw.KEY_G)
    s.step()
    ui.key(w,glfw.KEY_SPACE)
    assert s.paused
    ui.key(w,glfw.KEY_RIGHT)
    assert s.action is None
    ui.key(w,glfw.KEY_LEFT)
    ui.key(w,glfw.KEY_V)
    ui.draw()
    ui.key(w,glfw.KEY_F)
    ui.draw()
    ui.key(w,glfw.KEY_C)
    ui.key(w,glfw.KEY_P)
    assert s.mode=="shared"
    for i,name in enumerate(ROBOTS):
        ui.key(w,glfw.KEY_1+i)
        assert s.env.robot==name
        ui.key(w,glfw.KEY_G)
        captured = False
        while s.action:
            s.step()
            if s.env.phase=="carry" and not captured:
                rect = ui.draw()
                pixels = np.empty((rect.height,rect.width,3),np.uint8)
                mj.mjr_readPixels(pixels,None,rect,ui.ctx)
                if pixels.std()<5:
                    raise RuntimeError("Empty frame")
                if out:
                    (out/(name+".png")).write_bytes(base64.b64decode(png(pixels[::-1])))
                captured = True
        ui.draw()
        if not captured or not s.env.score["success"]:
            raise RuntimeError(f"Interrupted grasp for {name}")


def show(robot="panda",item="cube",seed=42,hidden=False,out=None,*,
         continuous=False,mode="rule",noisy=False):
    if not glfw.init():
        raise RuntimeError("GLFW unavailable")
    ui = win = None
    try:
        glfw.window_hint(glfw.VISIBLE,not hidden)
        version = "v0.21" if continuous else "v0.20"
        win = glfw.create_window(1200,760,"Grasp Lab  /  "+version,None,None)
        if not win:
            raise RuntimeError("Cannot create OpenGL context")
        glfw.set_window_size_limits(win,1080,530,glfw.DONT_CARE,glfw.DONT_CARE)
        glfw.make_context_current(win)
        glfw.swap_interval(0 if hidden else 1)
        ui = Window(win,Session(robot,item,seed,continuous,mode,noisy))
        if hidden:
            return smoke(ui,out)
        while not glfw.window_should_close(win):
            t = time.monotonic()
            ui.s.step()
            ui.draw()
            glfw.swap_buffers(win)
            glfw.wait_events_timeout(max(.001,(.016 if ui.s.action else .04)-(time.monotonic()-t)))
    finally:
        if ui and ui.ctx:
            ui.ctx.free()
        if win:
            glfw.destroy_window(win)
        glfw.terminate()


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--robot",choices=ROBOTS,default="panda")
    p.add_argument("--item",choices=ITEMS,default="cube")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path)
    p.add_argument("--continuous",action="store_true")
    p.add_argument("--mode",choices=MODES+("zero","adapt_5","adapt_15","source_heldout"),default="rule")
    p.add_argument("--noisy",action="store_true")
    a = p.parse_args()
    allowed = ("zero","adapt_5","adapt_15") if a.robot=="so101" else ("source_heldout",)
    if a.mode not in MODES and (not a.continuous or a.mode not in allowed):
        p.error("Selected policy is not available for this robot (check --continuous).")
    if a.smoke and (a.mode!="rule" or a.noisy):
        p.error("The existing --smoke starts in --mode rule with known pose.")
    show(a.robot,a.item,a.seed,a.smoke,a.out,continuous=a.continuous,mode=a.mode,noisy=a.noisy)
