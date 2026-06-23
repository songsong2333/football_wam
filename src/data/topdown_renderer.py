"""
Top-down pitch renderer: GameState -> RGB image.

方案 2 (top-down 渲染视频世界模型) 的渲染前端。把 424 维 tracking 描述的
GameState 渲染成 Cosmos3 fd 路径所需的 RGB 帧。纯 CPU / PIL / numpy,无 GPU
依赖 —— VAE encode 与 fd 训练在 GPU 侧进行 (见 video_world_model.py)。

设计要点:
- 确定性: 同一 GameState 永远渲染成同一张图 (无随机抗锯齿抖动)。
- 自然化风格: 双色草坪条纹 + 白色标线, 降低与 Cosmos3 自然视频预训练分布的距离。
- 视觉编码全部状态信息: 队伍色 (HOME/AWAY) + role 环色 + 速度箭头 + 球 +
  possession 环。这些就是原 424 维向量里需要保留进帧的信息。
- 缓存基础球场图 (条纹+标线) 只渲染一次, 每帧只叠加动态元素。

输出: float32 CHW, 范围 [0,1]。VAE 侧的 [-1,1] 归一化在 video_world_model 处理。
"""

from typing import List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .schemas import (
    GameState,
    PlayerState,
    PlayerRole,
    Team,
    FIELD_WIDTH,
    FIELD_HEIGHT,
    GOAL_WIDTH,
)

# 默认渲染尺寸 (方案 2 决策: 512², 短时序)
DEFAULT_SIZE = 512

# 队伍颜色 (HOME 红 / AWAY 蓝, 与 minimap.py 一致)
TEAM_FILL = {Team.HOME: (220, 40, 40), Team.AWAY: (40, 80, 220)}
TEAM_EDGE = {Team.HOME: (120, 0, 0), Team.AWAY: (0, 30, 120)}

# Role -> 环色, 按 GK/DEF/MID/FWD 分组, 让模型可学
ROLE_RING = {
    PlayerRole.GK: (255, 255, 0),    # 黄
    PlayerRole.CB: (255, 255, 255),  # 白
    PlayerRole.LB: (255, 255, 255),
    PlayerRole.RB: (255, 255, 255),
    PlayerRole.CDM: (0, 200, 200),   # 青
    PlayerRole.CM: (0, 200, 200),
    PlayerRole.LM: (0, 200, 200),
    PlayerRole.RM: (0, 200, 200),
    PlayerRole.CAM: (0, 200, 200),
    PlayerRole.LW: (255, 165, 0),    # 橙
    PlayerRole.RW: (255, 165, 0),
    PlayerRole.ST: (255, 165, 0),
    PlayerRole.CF: (255, 165, 0),
}

# 草坪条纹两色 (自然化的深浅绿, 对比够肉眼可辨)
GRASS_A = (38, 124, 52)
GRASS_B = (28, 96, 40)
MARKING_WHITE = (240, 240, 240)
BALL_COLOR = (250, 250, 250)


class TopDownRenderer:
    """渲染 GameState 到 top-down RGB 帧。

    Args:
        size: 输出边长 (像素), 默认 512。
        margin_frac: 球场与画布边缘的留白比例。
        player_radius_m: 球员标记半径 (米), 约 1.2m 接近真实占地。
        velocity_scale: 速度箭头长度 = speed(m/s) * velocity_scale (像素/(m/s))。
    """

    def __init__(
        self,
        size: int = DEFAULT_SIZE,
        margin_frac: float = 0.03,
        player_radius_m: float = 1.2,
        velocity_scale: float = 8.0,
    ):
        self.size = size
        self.margin = int(size * margin_frac)
        avail = size - 2 * self.margin
        # 米 -> 像素, 保持球场长宽比
        self.scale = min(avail / FIELD_WIDTH, avail / FIELD_HEIGHT)
        self.field_w_px = FIELD_WIDTH * self.scale
        self.field_h_px = FIELD_HEIGHT * self.scale
        self.offset_x = (size - self.field_w_px) / 2.0
        self.offset_y = (size - self.field_h_px) / 2.0
        self.player_radius_m = player_radius_m
        self.velocity_scale = velocity_scale

        # 缓存基础球场图 (PIL RGB)
        self._base = self._render_base_field()

    # ---- 坐标映射 ----
    def _to_px(self, x_m: float, y_m: float) -> Tuple[float, float]:
        """球场米坐标 -> 画布像素 (y 向下)."""
        return (self.offset_x + x_m * self.scale, self.offset_y + y_m * self.scale)

    def _r_px(self, radius_m: float) -> float:
        return max(1.0, radius_m * self.scale)

    # ---- 基础球场 ----
    def _render_base_field(self) -> Image.Image:
        img = Image.new("RGB", (self.size, self.size), (20, 20, 20))
        # 草坪条纹 (沿 x 方向, 7 条)
        num_stripes = 7
        stripe_w = self.field_w_px / num_stripes
        for i in range(num_stripes):
            x0 = self.offset_x + i * stripe_w
            color = GRASS_A if i % 2 == 0 else GRASS_B
            ImageDraw.Draw(img).rectangle(
                [x0, self.offset_y, x0 + stripe_w, self.offset_y + self.field_h_px],
                fill=color,
            )

        d = ImageDraw.Draw(img)
        w_white = max(1, int(2 * self.scale / 8))  # 标线粗细随分辨率缩放

        # 外框
        d.rectangle(
            [self._to_px(0, 0), self._to_px(FIELD_WIDTH, FIELD_HEIGHT)],
            outline=MARKING_WHITE, width=w_white,
        )
        # 中线
        mx, _ = self._to_px(FIELD_WIDTH / 2, 0)
        d.line([mx, self.offset_y, mx, self.offset_y + self.field_h_px],
               fill=MARKING_WHITE, width=w_white)
        # 中圈 + 中点
        cx, cy = self._to_px(FIELD_WIDTH / 2, FIELD_HEIGHT / 2)
        r_center = self._r_px(9.15)
        d.ellipse([cx - r_center, cy - r_center, cx + r_center, cy + r_center],
                  outline=MARKING_WHITE, width=w_white)
        d.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=MARKING_WHITE)

        # 禁区 / 小禁区 / 球门 (左右对称)
        self._draw_box(d, w_white, side="left")
        self._draw_box(d, w_white, side="right")
        self._draw_goal(d, w_white, side="left")
        self._draw_goal(d, w_white, side="right")

        # 角弧
        for (cxm, cym, s, e) in [
            (0, 0, 0, 90), (0, FIELD_HEIGHT, 270, 360),
            (FIELD_WIDTH, 0, 90, 180), (FIELD_WIDTH, FIELD_HEIGHT, 180, 270),
        ]:
            self._draw_arc_m(d, cxm, cym, 1.0, s, e, MARKING_WHITE, w_white)

        return img

    def _draw_box(self, d, w_white, side):
        pen_w, pen_h = 16.5, 40.3
        ga_w, ga_h = 5.5, 18.32
        if side == "left":
            d.rectangle([self._to_px(0, (FIELD_HEIGHT - pen_h) / 2),
                         self._to_px(pen_w, (FIELD_HEIGHT + pen_h) / 2)],
                        outline=MARKING_WHITE, width=w_white)
            d.rectangle([self._to_px(0, (FIELD_HEIGHT - ga_h) / 2),
                         self._to_px(ga_w, (FIELD_HEIGHT + ga_h) / 2)],
                        outline=MARKING_WHITE, width=w_white)
        else:
            d.rectangle([self._to_px(FIELD_WIDTH - pen_w, (FIELD_HEIGHT - pen_h) / 2),
                         self._to_px(FIELD_WIDTH, (FIELD_HEIGHT + pen_h) / 2)],
                        outline=MARKING_WHITE, width=w_white)
            d.rectangle([self._to_px(FIELD_WIDTH - ga_w, (FIELD_HEIGHT - ga_h) / 2),
                         self._to_px(FIELD_WIDTH, (FIELD_HEIGHT + ga_h) / 2)],
                        outline=MARKING_WHITE, width=w_white)

    def _draw_goal(self, d, w_white, side):
        gd_m = 1.5
        y0 = (FIELD_HEIGHT - GOAL_WIDTH) / 2
        y1 = (FIELD_HEIGHT + GOAL_WIDTH) / 2
        if side == "left":
            d.rectangle([self._to_px(-gd_m, y0), self._to_px(0, y1)],
                        outline=(200, 200, 200), width=w_white, fill=(90, 90, 90))
        else:
            d.rectangle([self._to_px(FIELD_WIDTH, y0), self._to_px(FIELD_WIDTH + gd_m, y1)],
                        outline=(200, 200, 200), width=w_white, fill=(90, 90, 90))

    def _draw_arc_m(self, d, cxm, cym, r_m, start, end, color, width):
        cx, cy = self._to_px(cxm, cym)
        r = self._r_px(r_m)
        d.arc([cx - r, cy - r, cx + r, cy + r], start=start, end=end,
              fill=color, width=width)

    # ---- 动态叠加 ----
    def _draw_player(self, d, player: PlayerState):
        cx, cy = self._to_px(player.position[0], player.position[1])
        r = self._r_px(self.player_radius_m)
        # 阴影 (轻微, 增加自然感)
        d.ellipse([cx - r + 1, cy - r + 2, cx + r + 1, cy + r + 2],
                  fill=(0, 0, 0, 0) if False else (15, 40, 18))
        # role 环
        ring = ROLE_RING.get(player.role, (200, 200, 200))
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=ring)
        # 队伍色填充 (略小)
        rr = r * 0.7
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                  fill=TEAM_FILL[player.team], outline=TEAM_EDGE[player.team], width=1)
        # 速度箭头
        self._draw_velocity_arrow(d, cx, cy, player.velocity, TEAM_FILL[player.team])

    def _draw_velocity_arrow(self, d, cx, cy, velocity, color):
        vx, vy = velocity
        speed = (vx * vx + vy * vy) ** 0.5
        if speed < 0.2:
            return
        length = min(speed * self.velocity_scale, 22)
        # 球场 y 向上映到像素 y 向下
        ex = cx + vx / (speed + 1e-6) * length
        ey = cy + vy / (speed + 1e-6) * length
        d.line([cx, cy, ex, ey], fill=color, width=3)
        # 箭头头
        d.ellipse([ex - 2, ey - 2, ex + 2, ey + 2], fill=color)

    def _draw_ball(self, d, state: GameState):
        bx, by = self._to_px(state.ball.position[0], state.ball.position[1])
        r = self._r_px(0.6)
        # possession 环 (HOME 红 / AWAY 蓝 / NEUTRAL 灰)
        poss_color = TEAM_FILL.get(state.possession, (160, 160, 160))
        d.ellipse([bx - r - 2, by - r - 2, bx + r + 2, by + r + 2],
                  outline=poss_color, width=2)
        d.ellipse([bx - r, by - r, bx + r, by + r], fill=BALL_COLOR, outline=(60, 60, 60))
        self._draw_velocity_arrow(d, bx, by, state.ball.velocity, (255, 255, 120))

    # ---- 公共 API ----
    def render(self, state: GameState) -> np.ndarray:
        """渲染单帧 -> (3, H, W) float32 [0,1]."""
        img = self._base.copy()
        d = ImageDraw.Draw(img)
        for player in state.active_players:
            self._draw_player(d, player)
        self._draw_ball(d, state)
        arr = np.asarray(img, dtype=np.float32) / 255.0  # (H, W, 3)
        return np.transpose(arr, (2, 0, 1))  # (3, H, W)

    def render_batch(self, states: Sequence[GameState]) -> np.ndarray:
        """渲染一批 -> (B, 3, H, W) float32 [0,1]."""
        out = np.empty((len(states), 3, self.size, self.size), dtype=np.float32)
        for i, s in enumerate(states):
            out[i] = self.render(s)
        return out

    def render_uint8(self, state: GameState) -> np.ndarray:
        """渲染单帧 -> (H, W, 3) uint8, 便于存 PNG."""
        img = self._base.copy()
        d = ImageDraw.Draw(img)
        for player in state.active_players:
            self._draw_player(d, player)
        self._draw_ball(d, state)
        return np.asarray(img, dtype=np.uint8)


def _demo():
    """自测: 构造一个合成 GameState 并存 PNG, 供人工核对 (验证步骤 1)."""
    import os
    from .schemas import BallState

    players = []
    for team in [Team.HOME, Team.AWAY]:
        sign = -1 if team == Team.HOME else 1
        for j in range(11):
            players.append(PlayerState(
                player_id=f"{team.value}_{j}",
                team=team,
                position=(52.5 + sign * 20 + (j % 6) * 3, 15 + j * 3.5),
                velocity=(sign * 1.5, 0.2),
                role=list(PlayerRole)[j % len(PlayerRole)],
                jersey_number=j + 1,
            ))
    state = GameState(
        timestamp=0.0,
        ball=BallState(position=(52.5, 34.0), velocity=(2.0, 0.5)),
        players=players,
        possession=Team.HOME,
        score=(0, 0),
        frame_id=0,
    )

    renderer = TopDownRenderer(size=512)
    arr = renderer.render(state)
    print(f"render -> {arr.shape} dtype={arr.dtype} range=[{arr.min():.3f},{arr.max():.3f}]")
    assert arr.shape == (3, 512, 512)
    assert arr.dtype == np.float32

    out_path = os.path.join(os.path.dirname(__file__), "..", "..",
                            "data", "processed", "topdown_demo.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    Image.fromarray(renderer.render_uint8(state)).save(out_path)
    print(f"saved demo -> {out_path}")


if __name__ == "__main__":
    _demo()
