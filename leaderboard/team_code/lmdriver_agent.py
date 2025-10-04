# leaderboard/team_code/lmdriver_agent.py

import os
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
import carla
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
        surface = np.zeros((900, 1200, 3), np.uint8)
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
        input_size_num = input_size[-1]
    else:
        img_size = input_size
        input_size_num = input_size

    tfl = []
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


class LMDriveAgent(autonomous_agent.AutonomousAgent):
    def setup(self, path_to_conf_file):
        
        self._hic = None if DISABLE_DISPLAY else DisplayInterface()
        # self._hic = None
        # if not DISABLE_DISPLAY:
        #     if os.environ.get("DISPLAY", ""):
        #         try:
        #             self._hic = DisplayInterface()
        #             print("[display] overlay ON")
        #         except Exception as e:
        #             print(f"[display] OFF (pygame init failed: {e})")
        #             self._hic = None
        #     else:
        #         print("[display] OFF (no $DISPLAY). Set LMDRIVE_NO_DISPLAY=1 for headless.")

        self.track = autonomous_agent.Track.SENSORS
        self.step = -1
        self.wall_start = time.time()
        self.initialized = False
        self.rgb_front_transform = create_carla_rgb_transform(224)
        self.rgb_left_transform = create_carla_rgb_transform(128)
        self.rgb_right_transform = create_carla_rgb_transform(128)
        self.rgb_center_transform = create_carla_rgb_transform(128, need_scale=False)

        self.active_misleading_instruction = False
        self.remaining_misleading_frames = 0

        self.visual_feature_buffer = []
        self.max_seq = MAX_SEQ_FRAMES

        self.config = imp.load_source("MainModel", path_to_conf_file).GlobalConfig()

        self.turn_controller = PIDController(K_P=self.config.turn_KP, K_I=self.config.turn_KI, K_D=self.config.turn_KD, n=self.config.turn_n)
        self.speed_controller = PIDController(K_P=self.config.speed_KP, K_I=self.config.speed_KI, K_D=self.config.speed_KD, n=self.config.speed_n)

        model_cls = registry.get_model_class('vicuna_drive')

        # agent-side switches for notices
        self.agent_use_notice = bool(getattr(self.config, "agent_use_notice", True))
        self.sample_rate = self.config.sample_rate * 2  # CARLA 20 Hz

        # notice state
        self.curr_notice = ""
        self.curr_notice_frame_id = -1

        print('build model...')
        model = model_cls(
            preception_model=self.config.preception_model,
            preception_model_ckpt=self.config.preception_model_ckpt,
            llm_model=self.config.llm_model,
            max_txt_len=self.config.max_txt_len,
            use_notice_prompt=self.config.use_notice_prompt,
        )
        self.net = model

        print('load model...')
        self.net.load_state_dict(torch.load(self.config.lmdrive_ckpt)["model"], strict=False)

        # free up and set math modes
        gc.collect(); torch.cuda.empty_cache()
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

        # choose inference dtype
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.dtype = dtype

        try:
            print("[drive] vision_device:", getattr(self.net, "vision_device", "<unknown>"))
            print("[drive] llm_device:",    getattr(self.net, "llm_device", "<unknown>"))
        except Exception:
            pass

        # Move heavy vision parts to GPU, keep LLM on auto-offload
        for attr in ["visual_encoder", "vision_encoder", "vlm_visual_encoder", "image_encoder"]:
            if hasattr(self.net, attr):
                enc = getattr(self.net, attr)
                enc.to("cuda", dtype=self.dtype)
                enc.apply(_bn_to_float32)  # keep BN numerically stable
                break

        for attr in ["q_former", "qformer", "Qformer"]:
            if hasattr(self.net, attr):
                getattr(self.net, attr).to("cuda", dtype=self.dtype)
                break

        self.net.eval()
        self.softmax = torch.nn.Softmax(dim=1)
        self.prev_lidar = None
        self.prev_control = None
        self.curr_instruction = 'Drive safely.'
        self.sampled_scenarios = None
        self.instruction = ''

        self.save_path = None
        if SAVE_PATH is not None:
            now = datetime.datetime.now()
            string = pathlib.Path(os.environ["ROUTES"]).stem + "_"
            string += "_".join("%02d" % x for x in (now.month, now.day, now.hour, now.minute, now.second))
            print("Data save path:", string)
            self.save_path = pathlib.Path(SAVE_PATH) / string
            self.save_path.mkdir(parents=True, exist_ok=False)
            (self.save_path / "meta").mkdir(parents=True, exist_ok=False)

    def _init(self):
        self._route_planner = RoutePlanner(5, 50.0)
        self._route_planner.set_route(self._global_plan, True)
        self._instruction_planner = InstructionPlanner(self.scenario_cofing_name, True)
        self.initialized = True
        random.seed(''.join([str(x[0]) for x in self._global_plan]))

    def _get_position(self, tick_data):
        gps = tick_data["gps"]
        gps = (gps - self._route_planner.mean) * self._route_planner.scale
        return gps
    
    def sensors(self):
        sensors = [
            {
                "type": "sensor.camera.rgb",
                "x": 1.3, "y": 0.0, "z": 2.3,
                "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
                "width": 1200, "height": 900, "fov": 100,
                "id": "rgb_front",
            },
            {
                "type": "sensor.camera.rgb",
                "x": 1.3, "y": 0.0, "z": 2.3,
                "roll": 0.0, "pitch": 0.0, "yaw": -60.0,
                "width": 400, "height": 300, "fov": 100,
                "id": "rgb_left",
            },
            {
                "type": "sensor.camera.rgb",
                "x": 1.3, "y": 0.0, "z": 2.3,
                "roll": 0.0, "pitch": 0.0, "yaw": 60.0,
                "width": 400, "height": 300, "fov": 100,
                "id": "rgb_right",
            },
            {
                "type": "sensor.camera.rgb",
                "x": -1.3, "y": 0.0, "z": 2.3,
                "roll": 0.0, "pitch": 0.0, "yaw": 180.0,
                "width": 400, "height": 300, "fov": 100,
                "id": "rgb_rear",
            },
            {
                "type": "sensor.lidar.ray_cast",
                "x": 1.3, "y": 0.0, "z": 2.5,
                "roll": 0.0, "pitch": 0.0, "yaw": -90.0,
                "id": "lidar",
            },
            {
                "type": "sensor.other.imu",
                "x": 0.0, "y": 0.0, "z": 0.0,
                "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
                "sensor_tick": 0.05,
                "id": "imu",
            },
            {
                "type": "sensor.other.gnss",
                "x": 0.0, "y": 0.0, "z": 0.0,
                "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
                "sensor_tick": 0.01,
                "id": "gps",
            },
            {
                "type": "sensor.speedometer",
                "x": 0.0, "y": 0.0, "z": 0.0,
                "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
                "reading_frequency": 20,
                "id": "speed",
            },
        ]
        return sensors

    # def sensors(self):
    #     return [
    #         {
    #             "type": "sensor.camera.rgb",
    #             "x": 1.3, "y": 0.0, "z": 2.3,
    #             "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
    #             "width": 1200, "height": 900, "fov": 100,
    #             "id": "rgb_front",
    #         },
    #         {
    #             "type": "sensor.camera.rgb",
    #             "x": 1.3, "y": 0.0, "z": 2.3,
    #             "roll": 0.0, "pitch": 0.0, "yaw": -60.0,
    #             "width": 400, "height": 300, "fov": 100,
    #             "id": "rgb_left",
    #         },
    #         {
    #             "type": "sensor.camera.rgb",
    #             "x": 1.3, "y": 0.0, "z": 2.3,
    #             "roll": 0.0, "pitch": 0.0, "yaw": 60.0,
    #             "width": 400, "height": 300, "fov": 100,
    #             "id": "rgb_right",
    #         },
    #         {
    #             "type": "sensor.camera.rgb",
    #             "x": -1.3, "y": 0.0, "z": 2.3,
    #             "roll": 0.0, "pitch": 0.0, "yaw": 180.0,
    #             "width": 400, "height": 300, "fov": 100,
    #             "id": "rgb_rear",
    #         },
    #         {
    #             "type": "sensor.lidar.ray_cast",
    #             "x": 1.3, "y": 0.0, "z": 2.5,
    #             "roll": 0.0, "pitch": 0.0, "yaw": -90.0,
    #             "id": "lidar",
    #         },
    #         {"type": "sensor.other.imu",  "x": 0.0, "y": 0.0, "z": 0.0, "sensor_tick": 0.05, "id": "imu"},
    #         {"type": "sensor.other.gnss", "x": 0.0, "y": 0.0, "z": 0.0, "sensor_tick": 0.01, "id": "gps"},
    #         {
    #             "type": "sensor.speedometer",
    #             "x": 0.0, "y": 0.0, "z": 0.0,
    #             "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
    #             "reading_frequency": 20,
    #             "id": "speed",
    #         },
    #     ]

    def tick(self, input_data):
        rgb_front = cv2.cvtColor(input_data["rgb_front"][1][:, :, :3], cv2.COLOR_BGR2RGB)
        rgb_left = cv2.cvtColor(input_data["rgb_left"][1][:, :, :3], cv2.COLOR_BGR2RGB)
        rgb_right = cv2.cvtColor(input_data["rgb_right"][1][:, :, :3], cv2.COLOR_BGR2RGB)
        rgb_rear = cv2.cvtColor(input_data["rgb_rear"][1][:, :, :3], cv2.COLOR_BGR2RGB)
        gps = input_data["gps"][1][:2]
        speed = input_data["speed"][1]["speed"]
        compass = input_data["imu"][1][-1]
        if math.isnan(compass):
            compass = 0.0

        result = {
            "rgb_front": rgb_front,
            "rgb_left": rgb_left,
            "rgb_right": rgb_right,
            "rgb_rear": rgb_rear,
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

        lidar_processed, num_points = lidar_to_raw_features(lidar_unprocessed_full)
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

    def update_and_collect(self, image_embeds):
        sample_rate = 2
        self.visual_feature_buffer.append(image_embeds)

        # cap sequence length to save memory
        if len(self.visual_feature_buffer) > self.max_seq:
            self.visual_feature_buffer = self.visual_feature_buffer[-self.max_seq:]

        result = self.visual_feature_buffer[::self.sample_rate]
        if (len(self.visual_feature_buffer) - 1) % self.sample_rate != 0:
            result.append(self.visual_feature_buffer[-1])
        return torch.stack(result, 1)

    @torch.no_grad()
    def run_step(self, input_data, timestamp):
        if not self.initialized:
            self._init()

        self.step += 1
        tick_data = self.tick(input_data)

        # initial standstill to let sensors stabilize
        if self.step < 20:
            control = carla.VehicleControl()
            control.steer = 0.0
            control.throttle = 0.0
            control.brake = 1.0
            return control

        # cheap frame skipping: reuse previous control on odd frames
        if self.step % 2 != 0 and self.step > 4:
            return self.prev_control

        velocity = tick_data["speed"]

        # === Images -> GPU in half/bfloat16 ===
        rgb_front  = self.rgb_front_transform(Image.fromarray(tick_data["rgb_front"])).unsqueeze(0).to(device="cuda", dtype=self.dtype, non_blocking=True)
        rgb_left   = self.rgb_left_transform(Image.fromarray(tick_data["rgb_left"])).unsqueeze(0).to(device="cuda", dtype=self.dtype, non_blocking=True)
        rgb_right  = self.rgb_right_transform(Image.fromarray(tick_data["rgb_right"])).unsqueeze(0).to(device="cuda", dtype=self.dtype, non_blocking=True)
        rgb_rear   = self.rgb_right_transform(Image.fromarray(tick_data["rgb_rear"])).unsqueeze(0).to(device="cuda", dtype=self.dtype, non_blocking=True)
        rgb_center = self.rgb_center_transform(Image.fromarray(cv2.resize(tick_data["rgb_front"], (800, 600)))).unsqueeze(0).to(device="cuda", dtype=self.dtype, non_blocking=True)

        # === Language instructions / notices from dataset ===
        last_instruction = self._instruction_planner.command2instruct(self.town_id, tick_data, self._route_planner.route)
        last_notice = self._instruction_planner.pos2notice(self.sampled_scenarios, tick_data)
        last_traffic_light_notice = self._instruction_planner.traffic_notice(tick_data)
        last_misleading_instruction = self._instruction_planner.command2mislead(self.town_id, tick_data)

        if last_notice == "":
            last_notice = last_traffic_light_notice

        # Update instruction state (and occasionally inject misleading per paper)
        if self.curr_instruction != last_instruction or len(self.visual_feature_buffer) > 400:
            if self.remaining_misleading_frames > 0:
                self.remaining_misleading_frames -= 1
            else:
                self.active_misleading_instruction = False
                if last_misleading_instruction != "" and random.random() < 0.2:
                    self.curr_instruction = last_misleading_instruction
                    self.active_misleading_instruction = True
                    self.remaining_misleading_frames = 20
                else:
                    self.curr_instruction = last_instruction
                self.visual_feature_buffer = []
                self.curr_notice = ""
                self.curr_notice_frame_id = -1

        # === Fallback mapping if dataset instruction somehow empty ===
        if not self.curr_instruction:
            try:
                from agents.navigation.local_planner import RoadOption as RO
                cmd_val = tick_data.get("next_command", None)
                mapping = {
                    RO.LEFT.value:            "Next light, left.",
                    RO.RIGHT.value:           "Next light, right.",
                    RO.STRAIGHT.value:        "Go straight through the light.",
                    RO.LANE_FOLLOW.value:     "Keep lane.",
                }
                self.curr_instruction = mapping.get(cmd_val, "Drive carefully.")
            except Exception:
                self.curr_instruction = "Drive carefully."

        # === Build model input dict ===
        model_in = {
            "rgb_front":   rgb_front,
            "rgb_left":    rgb_left,
            "rgb_right":   rgb_right,
            "rgb_center":  rgb_center,
            "rgb_rear":    rgb_rear,
            "lidar":       torch.from_numpy(tick_data["lidar"]).to("cuda", non_blocking=True).float().unsqueeze(0),
            "num_points":  torch.tensor([tick_data["num_points"]], device="cuda").unsqueeze(0),
            "velocity":    torch.tensor([tick_data["speed"]], device="cuda").view(1, 1).float(),
            "target_point":torch.tensor(tick_data["target_point"], device="cuda").view(1, 2).float(),
            "text_input":  [self.curr_instruction],
        }

        # === Vision encode + forward under autocast ===
        with torch.autocast(device_type="cuda", dtype=self.dtype):
            image_embeds = self.net.visual_encoder(model_in)
            image_embeds = self.update_and_collect(image_embeds)
            model_in["valid_frames"] = [image_embeds.size(1)]

            # track when a NEW notice appears; insert at current tail frame
            if last_notice and last_notice != self.curr_notice:
                self.curr_notice = last_notice
                self.curr_notice_frame_id = image_embeds.size(1) - 1

            # Feed notice fields (lists of python values)
            if self.agent_use_notice:
                model_in["notice_text"] = [self.curr_notice or ""]
                nf = self.curr_notice_frame_id if self.curr_notice else -1
                model_in["notice_frame_id"] = [int(nf)]
            else:
                model_in["notice_text"] = [""]
                model_in["notice_frame_id"] = [-1]

            waypoints, is_end = self.net(model_in, inference_mode=True, image_embeds=image_embeds)

        # controller expects float32 CPU
        waypoints = waypoints[-1].view(5, 2).to(torch.float32)
        end_prob = self.softmax(is_end)[-1][1]  # probability last frame is end

        steer, throttle, brake, metadata = self.control_pid(waypoints, velocity)

        if end_prob > 0.75:
            self.visual_feature_buffer = []
            self.curr_notice = ""
            self.curr_notice_frame_id = -1

        if brake < 0.05:
            brake = 0.0
        if brake > 0.1:
            throttle = 0.0

        control = carla.VehicleControl()
        control.steer = float(steer) * 0.8
        control.throttle = float(throttle)
        control.brake = float(brake)

        # === UI / display (guarded for headless) ===
        if self._hic is not None:
            display_data = {}
            display_data["rgb_front"]  = cv2.resize(tick_data["rgb_front"], (1200, 900))
            display_data["rgb_left"]   = cv2.resize(tick_data["rgb_left"],  (280, 210))
            display_data["rgb_right"]  = cv2.resize(tick_data["rgb_right"], (280, 210))
            display_data["rgb_center"] = cv2.resize(tick_data["rgb_front"][330:570, 480:720], (210, 210))
            display_data["instruction"] = (
                f"Instruction: [Misleading] {self.curr_instruction}"
                if self.active_misleading_instruction
                else f"Instruction: {self.curr_instruction}"
            )
            display_data["time"] = f"Time: {timestamp:.3f}. Frames: {len(self.visual_feature_buffer)}. End prob: {float(end_prob):.2f}"
            display_data["meta_control"] = f"Throttle: {control.throttle:.2f}. Steer: {control.steer:.2f}. Brake: {control.brake:.2f}"
            display_data["waypoints"] = f"Waypoints: ({waypoints[0,0].item():.1f}, {-waypoints[0,1].item():.1f}), ({waypoints[1,0].item():.1f}, {-waypoints[1,1].item():.1f})"
            display_data["notice"] = f"Notice: {self.curr_notice or ''}"

            surface = self._hic.run_interface(display_data)
            tick_data["surface"] = surface

        # Save only if we actually rendered a surface
        if SAVE_PATH is not None and "surface" in tick_data:
            self.save(tick_data)

        # reuse previous control on skipped frames
        if self.step % 2 != 0 and self.step > 4:
            control = self.prev_control
        else:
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
        assert waypoints.size(0) == 5
        waypoints = waypoints.detach().to(torch.float32).cpu().numpy()

        # flip y (forward is negative in our waypoints)
        waypoints[:, 1] *= -1
        speed = velocity

        desired_speed = np.linalg.norm(waypoints[0] - waypoints[1]) * 2.0
        brake = desired_speed < self.config.brake_speed or (speed / desired_speed) > self.config.brake_ratio

        aim = (waypoints[1] + waypoints[0]) / 2.0
        angle = np.degrees(np.pi / 2 - np.arctan2(aim[1], aim[0])) / 90
        if speed < 0.01:
            angle = np.array(0.0)  # prevent integral wind-up at standstill
        steer = self.turn_controller.step(angle)
        steer = np.clip(steer, -1.0, 1.0)

        delta = np.clip(desired_speed - speed, 0.0, self.config.clip_delta)
        throttle = self.speed_controller.step(delta)
        throttle = np.clip(throttle, 0.0, self.config.max_throttle)
        throttle = throttle if not brake else 0.0

        metadata = {
            'speed': float(np.float64(speed)),
            'steer': float(steer),
            'throttle': float(throttle),
            'brake': float(brake),
            'wp_2': tuple(np.float64(x) for x in waypoints[1]),
            'wp_1': tuple(np.float64(x) for x in waypoints[0]),
            'desired_speed': float(np.float64(desired_speed)),
            'angle': float(np.float64(angle)),
            'aim': tuple(np.float64(x) for x in aim),
            'delta': float(np.float64(delta)),
        }

        return steer, throttle, brake, metadata
