# ==== native/load-order hardening (first lines) ====
import os
os.environ.pop("BNB_CUDA_VERSION", None)
os.environ.setdefault("BITSANDBYTES_NOWELCOME", "1")
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")

# CHANGE THIS:
# os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
# TO THIS:
os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")

os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256")
# ===================================================

# Optional: reduce native thread contention during agent setup
try:
    import torch
    torch.set_num_threads(1)
except Exception:
    pass

import json
import random
import datetime
import pathlib
import time
import imp
from collections import deque
import math

import yaml
import cv2
import gc
import torch
try:
    import carla  # will be ensured again below before first use
except Exception:
    carla = None
import numpy as np
from PIL import Image
from easydict import EasyDict
from torchvision import transforms

from leaderboard.autoagents import autonomous_agent
from team_code.planner import RoutePlanner, InstructionPlanner
from team_code.pid_controller import PIDController
from timm.models import create_model
from lavis.common.registry import registry
import torch.nn as nn 

try:
    import pygame
except ImportError:
    raise RuntimeError("cannot import pygame, make sure pygame package is installed")


SAVE_PATH = os.environ.get("SAVE_PATH", 'eval')
IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)

# ---- memory knobs (env overridable) ----
MAX_LIDAR_POINTS = int(os.getenv("LMDRIVE_LIDAR_POINTS", "20000"))  # was 40000
MAX_SEQ_FRAMES  = int(os.getenv("LMDRIVE_MAX_SEQ", "24"))           # cap temporal buffer
DISABLE_DISPLAY = int(os.getenv("LMDRIVE_NO_DISPLAY", "0"))         # 1 to skip pygame surface

 # make sure this import exists

def _bn_to_float32(m):
    if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
        m.float()



def rotate_lidar(lidar, angle):
    radian = np.deg2rad(angle)
    return lidar @ [
        [ np.cos(radian), np.sin(radian), 0, 0],
        [-np.sin(radian), np.cos(radian), 0, 0],
        [0,0,1,0],
        [0,0,0,1]
    ]

def lidar_to_raw_features(lidar):
    def preprocess(lidar_xyzr, lidar_painted=None):
        idx = (lidar_xyzr[:,0] > -1.2)&(lidar_xyzr[:,0] < 1.2)&(lidar_xyzr[:,1]>-1.2)&(lidar_xyzr[:,1]<1.2)
        idx = np.argwhere(idx)
        if lidar_painted is None:
            return np.delete(lidar_xyzr, idx, axis=0)
        else:
            return np.delete(lidar_xyzr, idx, axis=0), np.delete(lidar_painted, idx, axis=0)

    lidar_xyzr = preprocess(lidar)

    idxs = np.arange(len(lidar_xyzr))
    np.random.shuffle(idxs)
    lidar_xyzr = lidar_xyzr[idxs]

    # NOTE: respect the env knob
    max_pts = MAX_LIDAR_POINTS
    lidar = np.zeros((max_pts, 4), dtype=np.float32)
    num_points = min(max_pts, len(lidar_xyzr))
    lidar[:num_points, :4] = lidar_xyzr[:num_points]
    lidar[np.isinf(lidar)] = 0
    lidar[np.isnan(lidar)] = 0
    lidar = rotate_lidar(lidar, -90).astype(np.float32)
    return lidar, num_points


class DisplayInterface(object):
    def __init__(self):
        self._width = 1200
        self._height = 900
        self._surface = None

        pygame.init()
        pygame.font.init()
        self._clock = pygame.time.Clock()
        self._display = pygame.display.set_mode(
            (self._width, self._height), pygame.HWSURFACE | pygame.DOUBLEBUF
        )
        pygame.display.set_caption("LMDrive Agent")

    def run_interface(self, input_data):
        rgb = input_data['rgb_front']
        rgb_left = input_data['rgb_left']
        rgb_right = input_data['rgb_right']
        rgb_focus = input_data['rgb_center']
        surface = np.zeros((900, 1200, 3),np.uint8)
        surface[:, :1200] = rgb
        surface[:210,:280] = input_data['rgb_left']
        surface[:210, 920:1200] = input_data['rgb_right']
        surface[:210, 495:705] = input_data['rgb_center']
        surface = cv2.putText(surface, input_data['time'], (20,710), cv2.FONT_HERSHEY_TRIPLEX,0.75,(0,0,255), 1)
        surface = cv2.putText(surface, input_data['meta_control'], (20,740), cv2.FONT_HERSHEY_TRIPLEX,0.75,(0,0,255), 1)
        surface = cv2.putText(surface, input_data['waypoints'], (20,770), cv2.FONT_HERSHEY_TRIPLEX,0.75,(0,0,255), 1)
        surface = cv2.putText(surface, input_data['instruction'], (20,800), cv2.FONT_HERSHEY_TRIPLEX,0.75,(0,0,255), 1)
        surface = cv2.putText(surface, input_data['notice'], (20,830), cv2.FONT_HERSHEY_TRIPLEX,0.75,(0,0,255), 1)

        surface = cv2.putText(surface, 'Left  View', (60,245), cv2.FONT_HERSHEY_TRIPLEX,0.75,(139,69,19), 2)
        surface = cv2.putText(surface, 'Focus View', (535,245), cv2.FONT_HERSHEY_TRIPLEX,0.75,(139,69,19), 2)
        surface = cv2.putText(surface, 'Right View', (980,245), cv2.FONT_HERSHEY_TRIPLEX,0.75,(139,69,19), 2)

        surface[:210, 278:282] = [139,69,19]
        surface[:210, 493:497] = [139,69,19]
        surface[:210, 703:707] = [139,69,19]
        surface[:210, 918:922] = [139,69,19]
        surface[208:212, :280] = [139,69,19]
        surface[208:212, 920:1200] = [139,69,19]
        surface[208:212, 495:705] = [139,69,19]

        self._surface = pygame.surfarray.make_surface(surface.swapaxes(0,1))

        if self._surface is not None:
            self._display.blit(self._surface, (0, 0))

        pygame.display.flip()
        pygame.event.get()
        return surface

    def _quit(self):
        pygame.quit()


def get_entry_point():
    return "LMDriveAgent"


class Resize2FixedSize:
    def __init__(self, size):
        self.size = size

    def __call__(self, pil_img):
        pil_img = pil_img.resize(self.size)
        return pil_img


def create_carla_rgb_transform(
    input_size, need_scale=True, mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD
):

    if isinstance(input_size, (tuple, list)):
        img_size = input_size[-2:]
    else:
        img_size = input_size
    tfl = []

    if isinstance(input_size, (tuple, list)):
        input_size_num = input_size[-1]
    else:
        input_size_num = input_size

    if need_scale:
        if input_size_num == 112:
            tfl.append(Resize2FixedSize((170, 128)))
        elif input_size_num == 128:
            tfl.append(Resize2FixedSize((195, 146)))
        elif input_size_num == 224:
            tfl.append(Resize2FixedSize((341, 256)))
        elif input_size_num == 256:
            tfl.append(Resize2FixedSize((288, 288)))
        else:
            raise ValueError("Can't find proper crop size")
    tfl.append(transforms.CenterCrop(img_size))
    tfl.append(transforms.ToTensor())
    tfl.append(transforms.Normalize(mean=torch.tensor(mean), std=torch.tensor(std)))

    return transforms.Compose(tfl)


# team_code/lmdriver_agent.py  (drop-in class)

class LMDriveAgent(autonomous_agent.AutonomousAgent):
    # def setup(self, path_to_conf_file):

    # ---------- stability & debug helpers ----------

    @staticmethod
    def _safe_stats(t):
        import torch
        if t is None:
            return "None"
        try:
            dtype = str(t.dtype).replace("torch.", "")
            dev   = str(t.device)
            numel = t.numel()
            # min/max are fine for any dtype (guard empty)
            if numel:
                tmin = t.min().item()
                tmax = t.max().item()
            else:
                tmin = tmax = "n/a"

            # only check nan/inf for floating/complex
            is_floaty = t.is_floating_point() or t.is_complex()
            has_nan = bool(torch.isnan(t).any().item()) if is_floaty and numel else False
            has_inf = bool(torch.isinf(t).any().item()) if is_floaty and numel else False

            # mean/std rules:
            # - float/complex: compute directly
            # - integer/bool: compute on float32 cast (PyTorch restriction)
            if numel == 0:
                mean = "n/a"
                std  = "n/a"
            else:
                tt = t if is_floaty else t.to(torch.float32)
                mean = float(tt.mean().item())
                std  = float(tt.std(unbiased=False).item()) if numel > 1 else 0.0

            return (f"dtype={dtype} dev={dev} numel={numel} "
                    f"nan={has_nan} inf={has_inf} min={tmin} max={tmax} "
                    f"mean={mean} std={std}")
        except Exception as e:
            # never crash the forward because of logging
            try:
                shp = tuple(t.shape)
                dt  = str(t.dtype)
            except Exception:
                shp = "?"
                dt  = "?"
            return f"(stat-error: {e}; shape={shp}; dtype={dt})"

    def _disable_internal_autocast(self):
        import torch
        def _off(*args, **kwargs):
            # return a disabled autocast context (new API)
            return torch.amp.autocast("cuda", enabled=False)

        for obj_name in ["net", "visual_encoder", "llm_model", "Qformer"]:
            obj = getattr(self, obj_name, None) if obj_name == "net" else getattr(self.net, obj_name, None)
            if obj is None:
                continue
            # Common pattern in LAVIS/BLIP-2: a method that returns an autocast context
            if hasattr(obj, "maybe_autocast"):
                try:
                    setattr(obj, "maybe_autocast", _off)
                    print(f"[LMDriveAgent] disabled maybe_autocast on {obj_name}")
                except Exception as e:
                    print(f"[LMDriveAgent] could not patch maybe_autocast on {obj_name}: {e}")

    def _register_extra_nan_watch(self):
        import torch

        def _as_tensor(x):
            # find the first tensor in tuples/lists; otherwise return the tensor itself or None
            if isinstance(x, (list, tuple)):
                for xi in x:
                    if torch.is_tensor(xi):
                        return xi
                return None
            return x if torch.is_tensor(x) else None

        safe = self._safe_stats
        skip_in_modules = ("word_embeddings", "position_embeddings")  # inputs often Long; OUT is what we care about

        def _hook(name):
            lname = name.lower()
            def fn(mod, inp, out):
                ti = _as_tensor(inp)
                to = _as_tensor(out)
                if any(s in lname for s in skip_in_modules):
                    print(f"[nan-watch] {name} OUT: {safe(to)}")
                else:
                    print(f"[nan-watch] {name} IN: {safe(ti)} | OUT: {safe(to)}")
            return fn

        watch_keys = ["llm_proj", "qformer", "fusion", "decoder", "waypoints_generator",
                      "proj", "velocity_fc"]
        for nm, mod in self.net.named_modules():
            if any(k in nm.lower() for k in watch_keys):
                try:
                    mod.register_forward_hook(_hook(nm))
                    print(f"[nan-watch] hooked {nm}")
                except Exception as e:
                    print(f"[nan-watch] failed {nm}: {e}")

    def _has_planning_heads(self):
        mods = [n.lower() for n, _ in self.net.named_modules()]
        aliases = [
            ("waypoints_predictor", "end_predictor"),
            ("waypoints_head",     "is_end_head"),
            ("traj_head",          "end_head"),
        ]
        for a, b in aliases:
            if any(a in m for m in mods) and any(b in m for m in mods):
                return True, (a, b)
        return False, None

    def _dump_planning_inventory(self, tag="(unknown)"):
        names_params = [n for n, _ in self.net.named_parameters()
                        if any(k in n.lower() for k in ["way", "head", "end", "traj", "plan"])]
        names_mods = [n for n, _ in self.net.named_modules()
                      if any(k in n.lower() for k in ["way", "head", "end", "traj", "plan"])]
        print(f"[LMDriveAgent][inventory {tag}] model class = {type(self.net).__name__}")
        print(f"[LMDriveAgent][inventory {tag}] param hits (first 60): {names_params[:60]}")
        print(f"[LMDriveAgent][inventory {tag}]  mod  hits (first 60): {names_mods[:60]}")

    def _dump_forward_api(self):
        print("[LMDriveAgent] callable attrs that might be 'predict' methods:")
        for name in dir(self.net):
            lname = name.lower()
            try:
                attr = getattr(self.net, name)
            except Exception:
                continue
            if callable(attr) and any(k in lname for k in ["predict", "plan", "way", "traj"]):
                print("  -", name)

    def _register_nan_watch(self):
        import torch

        def _as_tensor(x):
            if isinstance(x, (tuple, list)):
                for xi in x:
                    if torch.is_tensor(xi):
                        return xi
                return None
            return x if torch.is_tensor(x) else None

        safe = self._safe_stats

        def _hook(name):
            def fn(mod, inp, out):
                ti = _as_tensor(inp)
                to = _as_tensor(out)
                print(f"[nan-watch] {name} IN: {safe(ti)} | OUT: {safe(to)}")
            return fn

        for nm, mod in self.net.named_modules():
            if any(k in nm.lower() for k in ["waypoints_predictor", "end_predictor"]):
                try:
                    mod.register_forward_hook(_hook(nm))
                    print(f"[nan-watch] hooked {nm}")
                except Exception as e:
                    print(f"[nan-watch] failed to hook {nm}: {e}")

    def _register_sanitize_prehooks(self):
        """
        Sanitize + normalize hidden_states before planner heads:
          - do ops in fp32 (avoid overflow), then cast to the head's dtype/device
          - nan_to_num, tighter clamp (±128), per-token LayerNorm
        """
        import torch
        import torch.nn.functional as F

        def _make_prehook(mod, name):
            try:
                p0 = next(mod.parameters())
                tgt_dtype = p0.dtype
                tgt_device = p0.device
            except StopIteration:
                tgt_dtype = torch.float32
                tgt_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            def fn(_mod, inputs):
                if not inputs:
                    return
                x = inputs[0]
                if not torch.is_tensor(x):
                    return

                x32 = x.to(torch.float32, non_blocking=True)
                x32 = torch.nan_to_num(x32, nan=0.0, posinf=0.0, neginf=0.0)
                x32 = x32.clamp_(-128.0, 128.0)  # keep scales tame

                # per-token LN on last dim
                if x32.dim() >= 1:
                    x32 = F.layer_norm(x32, (x32.shape[-1],))

                if x32.dtype != tgt_dtype or x32.device != tgt_device:
                    x32 = x32.to(device=tgt_device, dtype=tgt_dtype, non_blocking=True)
                return (x32,)
            return fn

        targets = ["waypoints_predictor", "waypoints_head", "end_predictor",
                   "is_end_head", "end_head", "traj_head"]

        for nm, m in self.net.named_modules():
            lname = nm.lower()
            if any(t in lname for t in targets):
                try:
                    m.register_forward_pre_hook(_make_prehook(m, nm))
                    print(f"[sanitize+prenorm+bridge] prehook on {nm}")
                except Exception as e:
                    print(f"[sanitize] failed on {nm}: {e}")

    def _register_output_clamps(self, max_wp: float = 50.0, max_end_logit: float = 12.0):
        """
        Post-clamp planner head outputs:
          - waypoints: bound to ±max_wp meters via tanh
          - end logits: clamp to ±max_end_logit to avoid extreme magnitudes
        """
        import torch

        def _make_post(name):
            lname = name.lower()
            is_wp  = ("waypoints" in lname) or ("traj_head" in lname) or ("waypoints_head" in lname)
            is_end = ("end_predictor" in lname) or ("end_head" in lname) or ("is_end_head" in lname)

            def fn(mod, inp, out):
                t = out
                if not torch.is_tensor(t):
                    return out
                if is_wp:
                    t = t.tanh_().mul_(float(max_wp))
                elif is_end:
                    t = t.clamp_(-float(max_end_logit), float(max_end_logit))
                return t
            return fn

        for nm, m in self.net.named_modules():
            lname = nm.lower()
            if any(k in lname for k in ["waypoints_predictor", "waypoints_head", "traj_head",
                                        "end_predictor", "end_head", "is_end_head"]):
                try:
                    m.register_forward_hook(_make_post(nm))
                    print(f"[post-clamp] hook on {nm}")
                except Exception as e:
                    print(f"[post-clamp] failed on {nm}: {e}")

    def _bridge_llm_dtype(self):
        import torch

        lm = getattr(self.net, "llm_model", None)
        if lm is None:
            return

        try:
            p0 = next(lm.parameters())
            tgt_dtype, tgt_device = p0.dtype, p0.device
        except StopIteration:
            tgt_dtype = torch.float16
            tgt_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Grab the inner language model (LLaMA/etc.)
        lang_model = getattr(lm, "language_model", None) or getattr(lm, "model", None)

        if lang_model is not None:
            # Preferred: get kwargs so we can edit inputs_embeds in-place
            def _pre_with_kwargs(_mod, args, kwargs):
                ie = kwargs.get("inputs_embeds", None)
                if torch.is_tensor(ie) and (ie.dtype != tgt_dtype or ie.device != tgt_device):
                    kwargs["inputs_embeds"] = ie.to(device=tgt_device, dtype=tgt_dtype, non_blocking=True)
                return args, kwargs

            # Fallback: older PyTorch API (no kwargs exposed to pre-hooks)
            def _pre_no_kwargs(_mod, args):
                # Can't see kwargs here; just pass through.
                return args

            try:
                # PyTorch >= 1.13: supports with_kwargs
                lang_model.register_forward_pre_hook(_pre_with_kwargs, with_kwargs=True)
                print(f"[LMDriveAgent] bridged LM dtype → {tgt_dtype} on {tgt_device} (pre-hook, with_kwargs=True).")
            except TypeError:
                # Older API
                lang_model.register_forward_pre_hook(_pre_no_kwargs)
                print(f"[LMDriveAgent] bridged LM dtype → {tgt_dtype} on {tgt_device} (pre-hook, with_kwargs=False).")

        # Also ensure the projection into the LM is on the LM's dtype/device
        if hasattr(self.net, "llm_proj"):
            def _post(_mod, _inp, out):
                if torch.is_tensor(out) and (out.dtype != tgt_dtype or out.device != tgt_device):
                    return out.to(device=tgt_device, dtype=tgt_dtype, non_blocking=True)
                return out
            try:
                self.net.llm_proj.register_forward_hook(_post)
                print("[LMDriveAgent] llm_proj output will be cast to LM dtype/device.")
            except Exception as e:
                print(f"[LMDriveAgent] llm_proj post-bridge hook failed: {e}")

    # ---------- main setup ----------
    def setup(self, path_to_conf_file):
        import os, gc, time, datetime, pathlib
        import torch

        # --- UI / bookkeeping ---
        self._hic = None if DISABLE_DISPLAY else DisplayInterface()
        self.track = autonomous_agent.Track.SENSORS
        self.step = -1
        self.wall_start = time.time()
        self.initialized = False
        self.rgb_front_transform  = create_carla_rgb_transform(224)
        self.rgb_left_transform   = create_carla_rgb_transform(128)
        self.rgb_right_transform  = create_carla_rgb_transform(128)
        self.rgb_center_transform = create_carla_rgb_transform(128, need_scale=False)

        self.active_misleading_instruction = False
        self.remaining_misleading_frames = 0

        self.visual_feature_buffer = []
        self.max_seq = MAX_SEQ_FRAMES

        self.config = imp.load_source("MainModel", path_to_conf_file).GlobalConfig()

        self.turn_controller = PIDController(
            K_P=self.config.turn_KP, K_I=self.config.turn_KI, K_D=self.config.turn_KD, n=self.config.turn_n
        )
        self.speed_controller = PIDController(
            K_P=self.config.speed_KP, K_I=self.config.speed_KI, K_D=self.config.speed_KD, n=self.config.speed_n
        )

        model_cls = registry.get_model_class("vicuna_drive")

        self.agent_use_notice = self.config.agent_use_notice
        self.traffic_light_notice = ""
        self.curr_notice = ""
        self.now_notice_frame_id = -1
        self.sample_rate = self.config.sample_rate * 2  # CARLA 20 Hz

        print("[LMDriveAgent] setup start", flush=True)

        # --- Build model (original author logic) ---
        print("[LMDriveAgent] build model (start)...", flush=True)
        model = model_cls(
            preception_model=self.config.preception_model,
            preception_model_ckpt=self.config.preception_model_ckpt,
            llm_model=self.config.llm_model,   # path to HF LLaVA folder
            max_txt_len=64,
            use_notice_prompt=self.config.agent_use_notice,
        )
        self.net = model
        print("[LMDriveAgent] build model (done). Now loading checkpoint...", flush=True)

        # disable internal autocast after model is constructed
        self._disable_internal_autocast()

        # -------- robust checkpoint load (w/ Q-Former remap) --------
        ckpt_path = getattr(self.config, "lmdrive_ckpt", None)
        if ckpt_path and os.path.isfile(ckpt_path):
            print(f"[LMDriveAgent] loading checkpoint: {ckpt_path}", flush=True)
            state_file = torch.load(ckpt_path, map_location="cpu")
            state_dict = state_file.get("model", state_file)

            # Strip DDP "module."
            if any(k.startswith("module.") for k in state_dict.keys()):
                state_dict = { (k[7:] if k.startswith("module.") else k): v for k,v in state_dict.items() }

            def _count_prefix(d, pfx): return sum(1 for k in d if k.startswith(pfx))
            print(f"[LMDriveAgent] ckpt key stats (pre-remap): "
                  f"bert.*={_count_prefix(state_dict,'bert.')}, "
                  f"qformer.*={_count_prefix(state_dict,'qformer.')}, "
                  f"Q-Former.*={_count_prefix(state_dict,'Q-Former.')}, "
                  f"Qformer.*={_count_prefix(state_dict,'Qformer.')}", flush=True)

            def _remap_qformer_keys(sd):
                out = {}
                for k,v in sd.items():
                    nk = k
                    if k.startswith("bert."):
                        nk = "Qformer." + k
                    elif k.startswith("qformer.") and not k.startswith("Qformer."):
                        nk = "Qformer." + k[len("qformer."):]
                    elif k.startswith("Q-Former."):
                        nk = "Qformer." + k[len("Q-Former."):]
                    out[nk] = v
                return out

            state_dict = _remap_qformer_keys(state_dict)
            print(f"[LMDriveAgent] ckpt key stats (post-remap): Qformer.*={_count_prefix(state_dict,'Qformer.')}", flush=True)

            # Fix 32001↔32000 token embed row mismatch
            we_key = "Qformer.bert.embeddings.word_embeddings.weight"
            if hasattr(self.net, "Qformer") and we_key in state_dict:
                w_ck = state_dict[we_key]
                w_tgt = self.net.Qformer.bert.embeddings.word_embeddings.weight
                if w_ck.shape != w_tgt.shape:
                    ck_rows, ck_dim = w_ck.shape
                    tgt_rows, tgt_dim = w_tgt.shape
                    use_dim = min(ck_dim, tgt_dim)
                    w_ck = w_ck[:, :use_dim]
                    if ck_rows >= tgt_rows:
                        w_ck = w_ck[:tgt_rows, :]
                    else:
                        pad = torch.zeros((tgt_rows - ck_rows, use_dim), dtype=w_ck.dtype)
                        w_ck = torch.cat([w_ck, pad], dim=0)
                    if w_ck.shape[1] < tgt_dim:
                        pad_c = torch.zeros((tgt_rows, tgt_dim - w_ck.shape[1]), dtype=w_ck.dtype)
                        w_ck = torch.cat([w_ck, pad_c], dim=1)
                    state_dict[we_key] = w_ck

            # Prune remaining mismatches
            model_state = self.net.state_dict()
            pruned = []
            for k,v in list(state_dict.items()):
                if k in model_state and model_state[k].shape != v.shape:
                    pruned.append((k, tuple(v.shape), tuple(model_state[k].shape)))
                    state_dict.pop(k, None)
            if pruned:
                print("[LMDriveAgent] pruning mismatched entries:", flush=True)
                for k, a, b in pruned[:20]:
                    print(f"  - {k}: ckpt{a} vs model{b}", flush=True)

            loaded = self.net.load_state_dict(state_dict, strict=False)

            # Inventory & API after load
            self._dump_planning_inventory("post-ckpt")
            ok, pair = self._has_planning_heads()
            print(f"[LMDriveAgent] planning heads: {'FOUND' if ok else 'MISSING'} {pair or ''}")
            self._dump_forward_api()

            # Summarize load result
            miss = list(getattr(loaded, "missing_keys", []))
            unex = list(getattr(loaded, "unexpected_keys", []))
            print(f"[LMDriveAgent] checkpoint loaded (missing={len(miss)}, unexpected={len(unex)})", flush=True)

            from collections import Counter
            def _top(k): return k.split('.')[0] if '.' in k else k
            ctr = Counter(_top(k) for k in miss)
            print("[LMDriveAgent] missing by module (top 10):", ctr.most_common(10), flush=True)

            show = [k for k in miss if k.startswith(("waypoints", "waypoints_predictor", "is_end", "end_", "llm_proj", "Qformer"))][:20]
            if show:
                print("[LMDriveAgent] sample of critical missing keys:", show, flush=True)
        else:
            print("[LMDriveAgent] no valid lmdrive_ckpt in config; skipping weight load.", flush=True)

        # ---- Light LLaVA sanity (info only) ----
        try:
            lm = getattr(self.net, "llm_model", None)
            is_8bit = False
            try:
                from bitsandbytes.nn import Linear8bitLt
                for m in (lm.modules() if lm else []):
                    if isinstance(m, Linear8bitLt):
                        is_8bit = True
                        break
            except Exception:
                pass
            emb_mean = None
            try:
                w = lm.language_model.model.embed_tokens.weight
                emb_mean = float(w.detach().abs().mean())
            except Exception:
                try:
                    w = lm.model.language_model.model.embed_tokens.weight
                    emb_mean = float(w.detach().abs().mean())
                except Exception:
                    pass
            print(f"[LMDriveAgent] LLaVA check: 8-bit={is_8bit}, embed |w| mean={emb_mean}")
        except Exception as e:
            print("[LMDriveAgent] WARNING: LLaVA probe skipped:", e)

        # ================== Device placement ==================
        gc.collect(); torch.cuda.empty_cache()
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

        # Vision encoder → CUDA fp32 (keep BN fp32)
        def _bn_to_float32(m):
            import torch.nn as nn
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.float()

        for attr in ["visual_encoder", "vision_encoder", "vlm_visual_encoder", "image_encoder"]:
            if hasattr(self.net, attr):
                enc = getattr(self.net, attr)
                enc.to("cuda", dtype=torch.float32)
                try: enc.apply(_bn_to_float32)
                except Exception: pass
                break

        # Q-Former / ln_vision / llm_proj → CUDA fp32 (stable LayerNorms)
        for attr in ["Qformer", "ln_vision", "llm_proj"]:
            if hasattr(self.net, attr):
                getattr(self.net, attr).to("cuda", dtype=torch.float32)

        # Driving heads (whatever names exist)
        for attr in ["waypoints_predictor", "waypoints_head", "is_end_head", "end_head", "end_predictor"]:
            if hasattr(self.net, attr):
                getattr(self.net, attr).to("cuda", dtype=torch.float32)

        print("[LMDriveAgent] Q-Former, ln_vision, llm_proj pinned to float32.", flush=True)

        # ---------- finite checks on key params (info-only) ----------
        import torch as _torch
        def _assert_finite(name, t):
            if t is None:
                print(f"[finite-check] {name}: NONE"); return
            try:
                ok = _torch.isfinite(t).all().item()
            except Exception:
                ok = True
            shape = tuple(t.shape) if hasattr(t, "shape") else "n/a"
            dtype  = getattr(t, "dtype", "n/a")
            print(f"[finite-check] {name}: {'OK' if ok else 'NON-FINITE!'} (shape={shape}, dtype={dtype})")

        if hasattr(self.net, "llm_proj"):
            _assert_finite("llm_proj.weight", getattr(self.net.llm_proj, "weight", None))
            _assert_finite("llm_proj.bias",   getattr(self.net.llm_proj, "bias",   None))

        if hasattr(self.net, "visual_encoder") and hasattr(self.net.visual_encoder, "velocity_fc"):
            _assert_finite("visual_encoder.velocity_fc.weight", getattr(self.net.visual_encoder.velocity_fc, "weight", None))
            _assert_finite("visual_encoder.velocity_fc.bias",   getattr(self.net.visual_encoder.velocity_fc, "bias",   None))

        if hasattr(self.net, "Qformer"):
            for n, p in list(self.net.Qformer.named_parameters())[:40]:
                if p is not None and ("embeddings" in n or "LayerNorm" in n or "dense" in n):
                    _assert_finite(f"Qformer.{n}", p.data)
        # --------------------------------------------------------------

        # ---- Bridge dtypes & stabilize heads (hooks after device placement) ----
        self._bridge_llm_dtype()
        self._register_sanitize_prehooks()
        self._register_output_clamps(max_wp=50.0, max_end_logit=12.0)
        self._register_extra_nan_watch()
        self._register_nan_watch()

        # ---- finalize agent state ----
        self.net.eval()
        self.softmax = torch.nn.Softmax(dim=1)
        self.prev_lidar = None
        self.prev_control = None
        self.curr_instruction = "Drive safely."
        self.sampled_scenarios = None
        self.instruction = ""

        # Create output folder
        self.save_path = None
        if SAVE_PATH is not None:
            now = datetime.datetime.now()
            string = pathlib.Path(os.environ["ROUTES"]).stem + "_"
            string += "_".join(map(lambda x: "%02d" % x, (now.month, now.day, now.hour, now.minute, now.second)))
            print("Data save path:", string)
            self.save_path = pathlib.Path(SAVE_PATH) / string
            self.save_path.mkdir(parents=True, exist_ok=False)
            (self.save_path / "meta").mkdir(parents=True, exist_ok=False)



    def _init(self):
        """Lightweight one-time boot that wiring was expecting."""
        if getattr(self, "initialized", False):
            return

        # --- Route planner (robust import) ---
        RoutePlanner = None
        try:
            # common LMDrive/Baseline location
            from team_code.planner import RoutePlanner as _RP
            RoutePlanner = _RP
        except Exception:
            try:
                # sometimes shipped as route_planner.py
                from team_code.route_planner import RoutePlanner as _RP
                RoutePlanner = _RP
            except Exception as e:
                print("[LMDriveAgent] WARNING: RoutePlanner import failed:", e)
                RoutePlanner = None

        if RoutePlanner is not None:
            try:
                self._route_planner = RoutePlanner(5, 50.0)
                if hasattr(self, "_global_plan") and self._global_plan:
                    # waypoints are provided by the leaderboard before the first tick
                    self._route_planner.set_route(self._global_plan, True)
                else:
                    print("[LMDriveAgent] WARNING: _global_plan not set yet; RoutePlanner will be lazy-initialized.")
            except Exception as e:
                print("[LMDriveAgent] WARNING: RoutePlanner init failed:", e)
                self._route_planner = None
        else:
            self._route_planner = None

        # --- Instruction planner (optional, tolerate absence) ---
        InstructionPlanner = None
        try:
            # adjust to your repo layout if needed
            from langauto.instruction_planner import InstructionPlanner as _IP
            InstructionPlanner = _IP
        except Exception:
            try:
                from team_code.instruction_planner import InstructionPlanner as _IP
                InstructionPlanner = _IP
            except Exception as e:
                print("[LMDriveAgent] INFO: InstructionPlanner not available:", e)
                InstructionPlanner = None

        scenario_name = getattr(self, "scenario_config_name", None) or getattr(self, "scenario_cofing_name", None)
        if InstructionPlanner is not None and scenario_name:
            try:
                self._instruction_planner = InstructionPlanner(scenario_name, True)
            except Exception as e:
                print("[LMDriveAgent] WARNING: InstructionPlanner init failed:", e)
                self._instruction_planner = None
        else:
            self._instruction_planner = None

        # --- Seed (best-effort) ---
        try:
            import random as _random
            if hasattr(self, "_global_plan") and self._global_plan:
                _random.seed("".join([str(x[0]) for x in self._global_plan]))
            else:
                _random.seed(0)
        except Exception:
            pass

        self.initialized = True
        print("[LMDriveAgent] _init completed (route_planner={}, instruction_planner={})"
            .format(self._route_planner is not None, self._instruction_planner is not None), flush=True)

    def __init__(self, path):
        # Keep __init__ feather-weight and DO NOT touch torch/cuda/bnb/carla here.
        print("[LMDriveAgent] __init__ enter", flush=True)

        # Call parent __init__ first; it will invoke self.setup(path_to_conf_file).
        super().__init__(path)

        # Light, local-only fields (do NOT overwrite attributes set in setup()).
        if not hasattr(self, "_rng"):
            import random
            self._rng = random.Random(0)

        # Do NOT do:
        # self.net = None
        # self.config = None

        print("[LMDriveAgent] __init__ leave", flush=True)



    def _get_position(self, tick_data):
        gps = tick_data["gps"]
        gps = (gps - self._route_planner.mean) * self._route_planner.scale
        return gps

    def sensors(self):
        return [
            {
                "type": "sensor.camera.rgb",
                "x": 1.3,
                "y": 0.0,
                "z": 2.3,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 0.0,
                "width": 1200,
                "height": 900,
                "fov": 100,
                "id": "rgb_front",
            },
            {
                "type": "sensor.camera.rgb",
                "x": 1.3,
                "y": 0.0,
                "z": 2.3,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": -60.0,
                "width": 400,
                "height": 300,
                "fov": 100,
                "id": "rgb_left",
            },
            {
                "type": "sensor.camera.rgb",
                "x": 1.3,
                "y": 0.0,
                "z": 2.3,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 60.0,
                "width": 400,
                "height": 300,
                "fov": 100,
                "id": "rgb_right",
            },
            {
                "type": "sensor.camera.rgb",
                "x": -1.3,
                "y": 0.0,
                "z": 2.3,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 180.0,
                "width": 400,
                "height": 300,
                "fov": 100,
                "id": "rgb_rear",
            },
            {
                "type": "sensor.lidar.ray_cast",
                "x": 1.3,
                "y": 0.0,
                "z": 2.5,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": -90.0,
                "id": "lidar",
            },
            {
                "type": "sensor.other.imu",
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 0.0,
                "sensor_tick": 0.05,
                "id": "imu",
            },
            {
                "type": "sensor.other.gnss",
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 0.0,
                "sensor_tick": 0.01,
                "id": "gps",
            },
            {"type": "sensor.speedometer", "reading_frequency": 20, "id": "speed"},
        ]

    def tick(self, input_data):

        rgb_front = cv2.cvtColor(input_data["rgb_front"][1][:, :, :3], cv2.COLOR_BGR2RGB)
        rgb_left = cv2.cvtColor(input_data["rgb_left"][1][:, :, :3], cv2.COLOR_BGR2RGB)
        rgb_right = cv2.cvtColor(
            input_data["rgb_right"][1][:, :, :3], cv2.COLOR_BGR2RGB
        )
        rgb_rear = cv2.cvtColor(
            input_data["rgb_rear"][1][:, :, :3], cv2.COLOR_BGR2RGB
        )
        gps = input_data["gps"][1][:2]
        speed = input_data["speed"][1]["speed"]
        compass = input_data["imu"][1][-1]
        if (
            math.isnan(compass) == True
        ):  # It can happen that the compass sends nan for a few frames
            compass = 0.0

        result = {
            "rgb_front": rgb_front,
            "rgb_left": rgb_left,
            "rgb_right": rgb_right,
            'rgb_rear': rgb_rear,
            "gps": gps,
            "speed": speed,
            "compass": compass,
        }

        pos = self._get_position(result)

        lidar_data = input_data['lidar'][1]
        result['raw_lidar'] = lidar_data

        lidar_unprocessed = lidar_data[..., :4]
        if self.prev_lidar is not None:
            lidar_unprocessed_full = np.concatenate([lidar_unprocessed, self.prev_lidar])
        else:
            lidar_unprocessed_full = lidar_unprocessed
        self.prev_lidar = lidar_unprocessed

        lidar_processed, num_points= lidar_to_raw_features(lidar_unprocessed_full)
        result['lidar'] = lidar_processed
        result['num_points'] = num_points

        result["gps"] = pos
        next_wp, next_cmd = self._route_planner.run_step(pos)
        result["next_waypoint"] = next_wp
        result["next_command"] = next_cmd.value
        result['measurements'] = [pos[0], pos[1], compass, speed]
        result['speed'] = speed

        theta = compass + np.pi / 2
        R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])

        local_command_point = np.array([next_wp[0] - pos[0], next_wp[1] - pos[1]])
        local_command_point = R.T.dot(local_command_point)
        result["target_point"] = local_command_point

        return result

    def _safe_get_instruction(self, tick_data):
    # Try the InstructionPlanner first
        if getattr(self, "_instruction_planner", None) is not None:
            try:
                return self._instruction_planner.command2instruct(
                    getattr(self, "town_id", None),
                    tick_data,
                    getattr(self._route_planner, "route", None),
                )
            except Exception as e:
                print("[LMDriveAgent] WARNING: InstructionPlanner failed:", e, flush=True)

        # Fallback: derive a simple instruction from the route planner (if available)
        try:
            route = getattr(self._route_planner, "route", None)
            if route and len(route) > 0:
                # route items are typically (waypoint, command)
                _, cmd = route[0]
                name = getattr(cmd, "name", str(cmd)).upper()
                mapping = {
                    "LANE_FOLLOW": "Follow the lane.",
                    "STRAIGHT": "Go straight.",
                    "LEFT": "Turn left.",
                    "RIGHT": "Turn right.",
                    "CHANGELANELEFT": "Change lane to the left.",
                    "CHANGELANERIGHT": "Change lane to the right.",
                    "STOP": "Stop.",
                    "YIELD": "Yield.",
                    "FOLLOWLANE": "Follow the lane.",  # some enums use this spelling
                }
                return mapping.get(name, "Follow the route and drive safely.")
        except Exception as e:
            print("[LMDriveAgent] WARNING: Fallback instruction from route failed:", e, flush=True)

        # Last-resort default
        return "Drive safely."

    def update_and_collect(self, image_embeds):
        if 'lane' in self.curr_instruction: # change lane
            sample_rate = 1
        else:
            sample_rate = 2
        sample_rate = 2
        self.visual_feature_buffer.append(image_embeds)

        # cap sequence length to save memory
        if len(self.visual_feature_buffer) > self.max_seq:
            self.visual_feature_buffer = self.visual_feature_buffer[-self.max_seq:]

        result = self.visual_feature_buffer[::self.sample_rate]
        if (len(self.visual_feature_buffer) -1) % self.sample_rate != 0:
            result.append(self.visual_feature_buffer[-1])
        return torch.stack(result, 1)
    
    def _safe_get_notice(self, tick_data):
    # If feature is off, always return neutral values
        if not getattr(self, "agent_use_notice", False):
            return "", -1

        ip = getattr(self, "_instruction_planner", None)
        if ip is None:
            return "", -1

        try:
            # Make sure we have sampled scenarios once if the planner exposes a sampler
            if getattr(self, "sampled_scenarios", None) is None and hasattr(ip, "sample"):
                try:
                    town = getattr(self, "town_id", None)
                    self.sampled_scenarios = ip.sample(town)
                except Exception as e:
                    print("[LMDriveAgent] WARNING: InstructionPlanner.sample failed:", e, flush=True)
                    self.sampled_scenarios = None

            # Ask the planner for a notice if it provides one
            if hasattr(ip, "pos2notice"):
                out = ip.pos2notice(self.sampled_scenarios, tick_data)
                if isinstance(out, tuple):
                    text, frame_id = out
                else:
                    text, frame_id = out, -1
                text = text or ""
                frame_id = -1 if frame_id is None else int(frame_id)
                return text, frame_id
        except Exception as e:
            print("[LMDriveAgent] WARNING: InstructionPlanner.pos2notice failed:", e, flush=True)

        return "", -1
    
    def _safe_command2instruct(self, town_id, tick_data, route):
        ip = getattr(self, "_instruction_planner", None)
        if ip is None or not hasattr(ip, "command2instruct"):
            return getattr(self, "curr_instruction", "Drive safely.")
        try:
            return ip.command2instruct(town_id, tick_data, route) or "Drive safely."
        except Exception as e:
            print("[LMDriveAgent] WARNING: InstructionPlanner.command2instruct failed:", e, flush=True)
            return "Drive safely."

    def _safe_traffic_notice(self, tick_data):
        # If you only want this when notice feature is on, also gate on agent_use_notice:
        # if not getattr(self, "agent_use_notice", False): return ""
        ip = getattr(self, "_instruction_planner", None)
        if ip is None or not hasattr(ip, "traffic_notice"):
            return ""
        try:
            return ip.traffic_notice(tick_data) or ""
        except Exception as e:
            print("[LMDriveAgent] WARNING: InstructionPlanner.traffic_notice failed:", e, flush=True)
            return ""

    def _safe_command2mislead(self, town_id, tick_data):
        ip = getattr(self, "_instruction_planner", None)
        if ip is None or not hasattr(ip, "command2mislead"):
            return ""
        try:
            return ip.command2mislead(town_id, tick_data) or ""
        except Exception as e:
            print("[LMDriveAgent] WARNING: InstructionPlanner.command2mislead failed:", e, flush=True)
            return ""



    @torch.no_grad()
    def run_step(self, input_data, timestamp):
        if not self.initialized:
            self._init()

        if not hasattr(self, "net") or self.net is None or not hasattr(self.net, "visual_encoder"):
            raise RuntimeError("LMDriveAgent not initialized correctly: self.net is None or missing visual_encoder.")

        self.step += 1
        tick_data = self.tick(input_data)

        # Let sensors settle
        if self.step < 20:
            control = carla.VehicleControl()
            control.steer = 0.0
            control.throttle = 0.0
            control.brake = 1.0
            return control

        # cheap frame skipping
        if self.step % 2 != 0 and self.step > 4 and self.prev_control is not None:
            return self.prev_control

        velocity = tick_data["speed"]

        # ====== Images -> GPU (fp32) ======
        rgb_front  = self.rgb_front_transform (Image.fromarray(tick_data["rgb_front"])).unsqueeze(0).to("cuda", dtype=torch.float32, non_blocking=True)
        rgb_left   = self.rgb_left_transform  (Image.fromarray(tick_data["rgb_left" ])).unsqueeze(0).to("cuda", dtype=torch.float32, non_blocking=True)
        rgb_right  = self.rgb_right_transform (Image.fromarray(tick_data["rgb_right"])).unsqueeze(0).to("cuda", dtype=torch.float32, non_blocking=True)
        rgb_rear   = self.rgb_right_transform (Image.fromarray(tick_data["rgb_rear" ])).unsqueeze(0).to("cuda", dtype=torch.float32, non_blocking=True)
        rgb_center = self.rgb_center_transform(Image.fromarray(cv2.resize(tick_data["rgb_front"], (800, 600)))).unsqueeze(0).to("cuda", dtype=torch.float32, non_blocking=True)

        # Notices / instructions
        if not hasattr(self, "curr_notice_frame_id"):
            self.curr_notice_frame_id = -1
        prev_notice = getattr(self, "curr_notice", "")
        self.curr_instruction = self._safe_get_instruction(tick_data)
        notice_text, notice_frame_id = self._safe_get_notice(tick_data)
        self.curr_notice = notice_text
        self.now_notice_frame_id = notice_frame_id
        last_traffic_light_notice = self._safe_traffic_notice(tick_data)
        last_notice = notice_text if notice_text else last_traffic_light_notice

        # ====== Build inputs (typed & sanitized) ======
        lidar = torch.from_numpy(tick_data["lidar"]).to("cuda", non_blocking=True).float()
        lidar = torch.nan_to_num(lidar, nan=0.0, posinf=0.0, neginf=0.0)

        # (B,) int64
        num_points_t = torch.tensor([int(tick_data["num_points"])], device="cuda", dtype=torch.long)

        vel_t = torch.tensor([tick_data["speed"]], device="cuda", dtype=torch.float32).view(1, 1)
        vel_t = torch.nan_to_num(vel_t, nan=0.0).clamp_(0.0, 60.0)

        tgt_t = torch.tensor(tick_data["target_point"], device="cuda", dtype=torch.float32).view(1, 2)
        tgt_t = torch.nan_to_num(tgt_t, nan=0.0).clamp_(-200.0, 200.0)

        model_in = {
            "rgb_front":   rgb_front,
            "rgb_left":    rgb_left,
            "rgb_right":   rgb_right,
            "rgb_center":  rgb_center,
            "rgb_rear":    rgb_rear,
            "lidar":       lidar.unsqueeze(0),
            "num_points":  num_points_t,
            "velocity":    vel_t,
            "target_point":tgt_t,
            "text_input":  [self.curr_instruction],
        }

        # ====== Vision encode (fp32) ======
        image_embeds = self.net.visual_encoder(model_in)
        image_embeds = torch.nan_to_num(image_embeds, nan=0.0, posinf=0.0, neginf=0.0).to(torch.float32)

        # Sequence buffer
        image_embeds = self.update_and_collect(image_embeds)
            # quick runtime probe of activations
        _min = float(image_embeds.min())
        _max = float(image_embeds.max())
        _mean = float(image_embeds.mean())
        _std  = float(image_embeds.std(unbiased=False))
        print(f"[dbg] embeds min/max: {_min} {_max}")
        print(f"[dbg] embeds mean/std: {_mean} {_std}")

        model_in["valid_frames"] = [image_embeds.size(1)]

        # ====== Strong but safe pre-conditioning before fusion ======
        # Clamp gross outliers
        image_embeds = image_embeds.clamp_(-1000.0, 1000.0)
        # Unit-norm along last dim to prevent scale blow-ups in attention/MLPs
        denom = image_embeds.norm(dim=-1, keepdim=True).clamp_(min=1e-6)
        image_embeds = image_embeds / denom
        # Keep in a modest range
        image_embeds = image_embeds.clamp_(-10.0, 10.0)

        # Attach notice right before fusion
        if last_notice and last_notice != prev_notice:
            self.curr_notice = last_notice
            self.curr_notice_frame_id = image_embeds.size(1) - 1
        if self.agent_use_notice:
            model_in["notice_text"]     = [self.curr_notice]
            model_in["notice_frame_id"] = [getattr(self, "curr_notice_frame_id", -1)]

        # ====== Fusion / Q-Former / heads in fp32 ======
        with torch.autocast("cuda", enabled=False):
            waypoints, is_end = self.net(model_in, inference_mode=True, image_embeds=image_embeds)

        waypoints = waypoints[-1].view(5, 2)
        if not torch.isfinite(waypoints).all():
            print("[drive] WARNING: NaN/Inf in waypoints – using safe straight-ahead fallback.")
            xs = torch.linspace(2.0, 10.0, steps=5, device=waypoints.device)
            waypoints = torch.stack([xs, torch.zeros_like(xs)], dim=1)

        waypoints = torch.nan_to_num(waypoints).clamp_(-50.0, 50.0).to(torch.float32)

        logits = is_end[-1].to(torch.float32)  # shape (2,)
        end_prob = 0.0 if not torch.isfinite(logits).all() else torch.softmax(logits, dim=-1)[1].item()
        steer, throttle, brake, metadata = self.control_pid(waypoints, velocity)

        if end_prob > 0.75:
            self.visual_feature_buffer = []
            self.curr_notice = ""
            self.curr_notice_frame_id = -1

        if brake < 0.05: brake = 0.0
        if brake > 0.1:  throttle = 0.0

        control = carla.VehicleControl()
        control.steer = float(steer) * 0.8
        control.throttle = float(throttle)
        control.brake = float(brake)

        # UI
        if self._hic is not None:
            display_data = {}
            display_data["rgb_front"]  = cv2.resize(tick_data["rgb_front"], (1200, 900))
            display_data["rgb_left"]   = cv2.resize(tick_data["rgb_left"], (280, 210))
            display_data["rgb_right"]  = cv2.resize(tick_data["rgb_right"], (280, 210))
            display_data["rgb_center"] = cv2.resize(tick_data["rgb_front"][330:570, 480:720], (210, 210))
            display_data["instruction"] = (
                f"Instruction: [Misleading] {model_in['text_input'][0]}"
                if self.active_misleading_instruction else f"Instruction: {model_in['text_input'][0]}"
            )
            display_data["time"] = f"Time: {timestamp:.3f}. Frames: {len(self.visual_feature_buffer)}. End prob: {end_prob:.2f}"
            display_data["meta_control"] = f"Throttle: {control.throttle:.2f}. Steer: {control.steer:.2f}. Brake: {control.brake:.2f}"
            display_data["waypoints"] = f"Waypoints: ({waypoints[0,0]:.1f}, {-waypoints[0,1]:.1f}), ({waypoints[1,0]:.1f}, {-waypoints[1,1]:.1f})"
            display_data["notice"] = f"Notice: {self.curr_notice}"
            surface = self._hic.run_interface(display_data)
            tick_data["surface"] = surface

        if SAVE_PATH is not None and "surface" in tick_data:
            self.save(tick_data)

        self.prev_control = control
        return control



    def save(self, tick_data):
        if "surface" not in tick_data:
            return
        frame = (self.step - 20)
        Image.fromarray(tick_data["surface"]).save(
            self.save_path / "meta" / ("%04d.jpg" % frame)
        )
        return

    def destroy(self):
        del self.net

    def control_pid(self, waypoints, velocity):
        '''
        Predicts vehicle control with a PID controller.
        Args:
            waypoints (tensor): predicted waypoints
            velocity (tensor): speedometer input
        '''
        assert(waypoints.size(0)==5)
        # waypoints = waypoints.data.cpu().numpy()
        waypoints = waypoints.detach().to(torch.float32).cpu().numpy()


        # flip y is (forward is negative in our waypoints)
        waypoints[:,1] *= -1
        speed = velocity

        desired_speed = np.linalg.norm(waypoints[0] - waypoints[1]) * 2.0
        brake = desired_speed < self.config.brake_speed or (speed / desired_speed) > self.config.brake_ratio

        aim = (waypoints[1] + waypoints[0]) / 2.0
        angle = np.degrees(np.pi / 2 - np.arctan2(aim[1], aim[0])) / 90
        if(speed < 0.01):
            angle = np.array(0.0) # When we don't move we don't want the angle error to accumulate in the integral
        steer = self.turn_controller.step(angle)
        steer = np.clip(steer, -1.0, 1.0)

        delta = np.clip(desired_speed - speed, 0.0, self.config.clip_delta)
        throttle = self.speed_controller.step(delta)
        throttle = np.clip(throttle, 0.0, self.config.max_throttle)
        throttle = throttle if not brake else 0.0

        metadata = {
            'speed': float(speed.astype(np.float64)),
            'steer': float(steer),
            'throttle': float(throttle),
            'brake': float(brake),
            'wp_2': tuple(waypoints[1].astype(np.float64)),
            'wp_1': tuple(waypoints[0].astype(np.float64)),
            'desired_speed': float(desired_speed.astype(np.float64)),
            'angle': float(angle.astype(np.float64)),
            'aim': tuple(aim.astype(np.float64)),
            'delta': float(delta.astype(np.float64)),
        }

        return steer, throttle, brake, metadata
