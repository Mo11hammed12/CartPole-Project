
"""
Role 3: Policy Grid Visualization, Checkpoint Verification,
and Realistic DQN Agent GIF.

Features:
- DQN policy grid visualization.
- Checkpoint save/load verification.
- Realistic car and pole rendering.
- Large readable telemetry.
- Visible pole angle gauge.
- Cart position indicator.
- Real DQN movement and actions.
- Best episode selection across multiple seeds.
- Right-to-left movement detection.
"""

from pathlib import Path
import math

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image, ImageDraw, ImageFont

# ============================================================
# 1. POLICY GRID VISUALIZATION
# ============================================================

def save_policy_grid(q_network, results_dir="results", grid_size=81):

    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)

    cart_positions = np.linspace(-2.4, 2.4, grid_size)
    pole_angles = np.linspace(-0.2095, 0.2095, grid_size)

    xx, yy = np.meshgrid(cart_positions, pole_angles)

    states = np.column_stack([
        xx.ravel(),
        np.zeros(xx.size),
        yy.ravel(),
        np.zeros(xx.size),
    ]).astype(np.float32)

    device = next(q_network.parameters()).device

    q_network.eval()

    with torch.no_grad():

        q_values = q_network(
            torch.as_tensor(
                states,
                dtype=torch.float32,
                device=device
            )
        )

        actions = (
            q_values.argmax(dim=1)
            .cpu()
            .numpy()
            .reshape(xx.shape)
        )

    fig, ax = plt.subplots(figsize=(10, 7))

    plot = ax.contourf(
        xx,
        yy,
        actions,
        levels=[-0.5, 0.5, 1.5],
        alpha=0.9,
        cmap="coolwarm"
    )

    ax.set_xlabel("Cart Position", fontsize=13)
    ax.set_ylabel("Pole Angle (Radians)", fontsize=13)

    ax.set_title(
        "DQN Policy Grid",
        fontsize=17,
        fontweight="bold"
    )

    colorbar = fig.colorbar(
        plot,
        ax=ax,
        ticks=[0, 1]
    )

    colorbar.ax.set_yticklabels([
        "Push Left (0)",
        "Push Right (1)"
    ])

    ax.grid(alpha=0.2)

    fig.tight_layout()

    path = out / "policy_grid.png"

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Policy grid saved to: {path.resolve()}")

    return path

# ============================================================
# 2. CHECKPOINT VERIFICATION
# ============================================================

def verify_save_load(
    q_network,
    checkpoint_path,
    hidden_dim=128
):

    from evaluation import load_model

    loaded_network, checkpoint = load_model(
        checkpoint_path,
        state_dim=4,
        action_dim=2,
        hidden_dim=hidden_dim
    )

    device = next(q_network.parameters()).device

    test_states = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [-0.5, 0.1, -0.05, 0.02],
        [0.5, -0.1, 0.05, -0.02],
    ], dtype=np.float32)

    q_network.eval()
    loaded_network.eval()

    with torch.no_grad():

        original_q = q_network(
            torch.as_tensor(
                test_states,
                dtype=torch.float32,
                device=device
            )
        ).cpu().numpy()

        loaded_q = loaded_network(
            torch.as_tensor(
                test_states,
                dtype=torch.float32,
                device="cpu"
            )
        ).cpu().numpy()

    same = np.allclose(
        original_q,
        loaded_q,
        atol=1e-6
    )

    print("\n========== CHECKPOINT VERIFICATION ==========")

    print(
        "Save/load verification:",
        "PASSED" if same else "FAILED"
    )

    print(
        "Original actions:",
        original_q.argmax(axis=1).tolist()
    )

    print(
        "Loaded actions:",
        loaded_q.argmax(axis=1).tolist()
    )

    if not same:

        raise RuntimeError(
            "Loaded checkpoint does not reproduce "
            "the original network outputs."
        )

    return loaded_network, checkpoint

# ============================================================
# 3. FONT LOADER
# ============================================================

def _get_font(font_size, bold=False, scale=2):

    candidates = (
        ["arialbd.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["arial.ttf", "DejaVuSans.ttf"]
    )

    for font_name in candidates:

        try:

            return ImageFont.truetype(
                font_name,
                font_size * scale
            )

        except OSError:
            continue

    return ImageFont.load_default()

# ============================================================
# 4. REALISTIC CARTPOLE FRAME
# ============================================================

def _draw_realistic_cartpole_frame(
    state,
    step,
    total_reward,
    model_name,
    wheel_angle=0.0,
    visual_x=None,
    size=(1200, 680),
    action=None
):

    width, height = size
    scale = 2

    img = Image.new(
        "RGB",
        (width * scale, height * scale),
        (226, 237, 247)
    )

    d = ImageDraw.Draw(img)

    def sc(v):
        return int(round(v * scale))

    font_title = _get_font(25, True)
    font_value = _get_font(23, True)
    font_label = _get_font(18)
    font_action = _get_font(24, True)
    font_gauge = _get_font(19, True)

    # --------------------------------------------------------
    # SKY
    # --------------------------------------------------------

    d.rectangle(
        (0, 0, sc(width), sc(475)),
        fill=(224, 237, 247)
    )

    d.ellipse(
        (sc(970), sc(55), sc(1050), sc(135)),
        fill=(255, 220, 140)
    )

    for x, y, r in [
        (120, 220, 30),
        (160, 205, 40),
        (205, 220, 30),
        (850, 240, 30),
        (900, 225, 40),
        (950, 240, 30)
    ]:

        d.ellipse(
            (
                sc(x-r), sc(y-r),
                sc(x+r), sc(y+r)
            ),
            fill=(202, 220, 229)
        )

    d.polygon(
        [
            (sc(0), sc(425)),
            (sc(200), sc(340)),
            (sc(400), sc(425)),
            (sc(650), sc(335)),
            (sc(850), sc(425)),
            (sc(1050), sc(350)),
            (sc(1200), sc(425))
        ],
        fill=(190, 211, 219)
    )

    # --------------------------------------------------------
    # TRACK
    # --------------------------------------------------------

    track_y = 475

    d.rectangle(
        (0, sc(track_y), sc(width), sc(height)),
        fill=(43, 54, 68)
    )

    d.rectangle(
        (0, sc(track_y), sc(width), sc(track_y + 9)),
        fill=(25, 35, 48)
    )

    for x in range(-40, width + 60, 100):

        d.rounded_rectangle(
            (
                sc(x), sc(565),
                sc(x + 55), sc(572)
            ),
            radius=sc(3),
            fill=(205, 216, 223)
        )

    # --------------------------------------------------------
    # CART POSITION
    # --------------------------------------------------------

    if visual_x is None:

        cart_x = (
            width / 2
            + float(np.clip(state[0] / 2.4, -1, 1))
            * (width * 0.36)
        )

    else:

        cart_x = (
            width / 2
            + float(np.clip(visual_x, -1, 1))
            * (width * 0.36)
        )

    # --------------------------------------------------------
    # SHADOW
    # --------------------------------------------------------

    d.ellipse(
        (
            sc(cart_x - 115),
            sc(477),
            sc(cart_x + 115),
            sc(505)
        ),
        fill=(31, 41, 51)
    )

    # --------------------------------------------------------
    # POLE
    # --------------------------------------------------------

    angle = float(state[2])

    pole_len = 205

    pivot = (cart_x, 395)

    tip = (
        cart_x + math.sin(angle) * pole_len,
        395 - math.cos(angle) * pole_len
    )

    # Pole outline

    d.line(
        (
            sc(pivot[0]), sc(pivot[1]),
            sc(tip[0]), sc(tip[1])
        ),
        fill=(30, 40, 50),
        width=sc(22)
    )

    # Metallic shaft

    d.line(
        (
            sc(pivot[0]), sc(pivot[1]),
            sc(tip[0]), sc(tip[1])
        ),
        fill=(180, 197, 211),
        width=sc(14)
    )

    # Highlight

    d.line(
        (
            sc(pivot[0]-3), sc(pivot[1]),
            sc(tip[0]-3), sc(tip[1])
        ),
        fill=(248, 251, 255),
        width=sc(4)
    )

    # Pole tip

    d.ellipse(
        (
            sc(tip[0]-13),
            sc(tip[1]-13),
            sc(tip[0]+13),
            sc(tip[1]+13)
        ),
        fill=(237, 91, 75),
        outline=(65, 43, 40),
        width=sc(3)
    )

    # Pivot

    d.ellipse(
        (
            sc(cart_x-17),
            sc(395-17),
            sc(cart_x+17),
            sc(395+17)
        ),
        fill=(225, 235, 242),
        outline=(30, 48, 63),
        width=sc(5)
    )

    # --------------------------------------------------------
    # CAR BODY
    # --------------------------------------------------------

    d.rounded_rectangle(
        (
            sc(cart_x-112),
            sc(395),
            sc(cart_x+112),
            sc(470)
        ),
        radius=sc(23),
        fill=(17, 70, 117),
        outline=(9, 35, 59),
        width=sc(5)
    )

    d.rounded_rectangle(
        (
            sc(cart_x-87),
            sc(375),
            sc(cart_x+75),
            sc(432)
        ),
        radius=sc(17),
        fill=(36, 119, 179),
        outline=(18, 61, 94),
        width=sc(3)
    )

    # Roof

    d.polygon(
        [
            (sc(cart_x-58), sc(378)),
            (sc(cart_x-30), sc(340)),
            (sc(cart_x+35), sc(340)),
            (sc(cart_x+65), sc(378))
        ],
        fill=(28, 91, 137),
        outline=(17, 47, 70)
    )

    # Windows

    d.polygon(
        [
            (sc(cart_x-48), sc(373)),
            (sc(cart_x-25), sc(346)),
            (sc(cart_x+1), sc(346)),
            (sc(cart_x+1), sc(373))
        ],
        fill=(171, 216, 235)
    )

    d.polygon(
        [
            (sc(cart_x+10), sc(346)),
            (sc(cart_x+30), sc(346)),
            (sc(cart_x+51), sc(373)),
            (sc(cart_x+10), sc(373))
        ],
        fill=(137, 197, 223)
    )

    # Headlights

    d.rounded_rectangle(
        (
            sc(cart_x-119), sc(410),
            sc(cart_x-102), sc(432)
        ),
        radius=sc(5),
        fill=(245, 248, 250)
    )

    d.rounded_rectangle(
        (
            sc(cart_x+102), sc(410),
            sc(cart_x+119), sc(432)
        ),
        radius=sc(5),
        fill=(255, 190, 95)
    )

    # --------------------------------------------------------
    # WHEELS
    # --------------------------------------------------------

    for wx in (cart_x-70, cart_x+70):

        wy = 470
        r = 29

        d.ellipse(
            (
                sc(wx-r), sc(wy-r),
                sc(wx+r), sc(wy+r)
            ),
            fill=(18, 23, 29),
            outline=(8, 12, 17),
            width=sc(4)
        )

        d.ellipse(
            (
                sc(wx-17), sc(wy-17),
                sc(wx+17), sc(wy+17)
            ),
            fill=(154, 169, 181),
            outline=(225, 232, 237),
            width=sc(3)
        )

        for spoke in range(8):

            a = wheel_angle + spoke * math.pi / 4

            ex = wx + math.cos(a) * 14
            ey = wy + math.sin(a) * 14

            d.line(
                (
                    sc(wx), sc(wy),
                    sc(ex), sc(ey)
                ),
                fill=(65, 80, 95),
                width=sc(3)
            )

        d.ellipse(
            (
                sc(wx-5), sc(wy-5),
                sc(wx+5), sc(wy+5)
            ),
            fill=(35, 45, 55)
        )

    # --------------------------------------------------------
    # TELEMETRY PANEL
    # --------------------------------------------------------

    d.rounded_rectangle(
        (
            sc(25), sc(20),
            sc(430), sc(190)
        ),
        radius=sc(18),
        fill=(16, 28, 43),
        outline=(83, 112, 137),
        width=sc(2)
    )

    d.text(
        (sc(48), sc(38)),
        f"DQN | {model_name.upper()}",
        font=font_title,
        fill=(245, 249, 252)
    )

    d.text(
        (sc(48), sc(82)),
        f"STEP: {step:03d} / 500",
        font=font_value,
        fill=(91, 220, 190)
    )

    d.text(
        (sc(48), sc(119)),
        f"REWARD: {total_reward:.0f}",
        font=font_value,
        fill=(255, 211, 117)
    )

    d.text(
        (sc(48), sc(155)),
        f"POSITION: {state[0]:+.3f}",
        font=font_label,
        fill=(180, 210, 255)
    )

    # --------------------------------------------------------
    # ACTION PANEL
    # --------------------------------------------------------

    action_text = (
        "PUSH LEFT" if action == 0
        else "PUSH RIGHT" if action == 1
        else "WAIT"
    )

    action_color = (
        (255, 145, 120) if action == 0
        else (91, 220, 190) if action == 1
        else (220, 220, 220)
    )

    d.rounded_rectangle(
        (
            sc(760), sc(22),
            sc(1165), sc(90)
        ),
        radius=sc(16),
        fill=(16, 28, 43),
        outline=(83, 112, 137),
        width=sc(2)
    )

    d.text(
        (sc(790), sc(42)),
        action_text,
        font=font_action,
        fill=action_color
    )

    # --------------------------------------------------------
    # POLE ANGLE GAUGE
    # --------------------------------------------------------

    gauge_x = 1080
    gauge_y = 190
    gauge_r = 55

    d.ellipse(
        (
            sc(gauge_x-gauge_r),
            sc(gauge_y-gauge_r),
            sc(gauge_x+gauge_r),
            sc(gauge_y+gauge_r)
        ),
        fill=(238, 244, 249),
        outline=(80, 105, 125),
        width=sc(4)
    )

    d.line(
        (
            sc(gauge_x), sc(gauge_y+38),
            sc(gauge_x), sc(gauge_y-38)
        ),
        fill=(75, 95, 110),
        width=sc(4)
    )

    gx = gauge_x + math.sin(angle) * 40
    gy = gauge_y - math.cos(angle) * 40

    d.line(
        (
            sc(gauge_x), sc(gauge_y),
            sc(gx), sc(gy)
        ),
        fill=(225, 75, 65),
        width=sc(7)
    )

    d.ellipse(
        (
            sc(gx-7), sc(gy-7),
            sc(gx+7), sc(gy+7)
        ),
        fill=(225, 75, 65)
    )

    d.text(
        (sc(940), sc(260)),
        "POLE ANGLE",
        font=font_label,
        fill=(40, 55, 70)
    )

    d.text(
        (sc(960), sc(288)),
        f"{math.degrees(angle):+.2f} deg",
        font=font_gauge,
        fill=(30, 55, 75)
    )

    # --------------------------------------------------------
    # CART POSITION BAR
    # --------------------------------------------------------

    position_y = 530

    d.text(
        (sc(30), sc(position_y)),
        "CART POSITION",
        font=font_label,
        fill=(245, 248, 250)
    )

    bar_x1 = 260
    bar_x2 = 1140
    bar_y = 545

    d.rounded_rectangle(
        (
            sc(bar_x1),
            sc(bar_y),
            sc(bar_x2),
            sc(bar_y+13)
        ),
        radius=sc(6),
        fill=(85, 100, 115)
    )

    marker_x = (
        bar_x1
        + (float(np.clip(state[0], -2.4, 2.4)) + 2.4)
        / 4.8
        * (bar_x2 - bar_x1)
    )

    d.ellipse(
        (
            sc(marker_x-10),
            sc(bar_y-8),
            sc(marker_x+10),
            sc(bar_y+21)
        ),
        fill=(91, 220, 190),
        outline=(255, 255, 255),
        width=sc(2)
    )

    d.text(
        (sc(bar_x1), sc(565)),
        "-2.4 LEFT",
        font=font_label,
        fill=(230, 235, 240)
    )

    d.text(
        (sc(bar_x2-120), sc(565)),
        "RIGHT +2.4",
        font=font_label,
        fill=(230, 235, 240)
    )

    return img.resize(
        size,
        Image.Resampling.LANCZOS
    )

# ============================================================
# 5. FIND BEST DQN EPISODE AND CREATE GIF
# ============================================================

def create_agent_gif(
    q_network,
    model_name="unknown",
    env_name="CartPole-v1",
    results_dir="results",
    seed=123,
    max_steps=500,
    fps=30,
    frame_skip=3,
    search_seeds=40
):

    import gymnasium as gym

    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)

    if q_network is None:
        raise ValueError(
            "A trained Q-network must be provided."
        )

    q_network.eval()

    best_episode = None
    best_score = float("-inf")
    best_seed = None
    best_right_then_left = False

    print(
        "\n========== SEARCHING FOR BEST POLICY TRAJECTORY =========="
    )

    # --------------------------------------------------------
    # SEARCH DIFFERENT ENVIRONMENT SEEDS
    # --------------------------------------------------------

    for current_seed in range(seed, seed + search_seeds):

        env = gym.make(env_name)

        state, _ = env.reset(seed=current_seed)

        states = []
        actions = []
        cumulative_rewards = []

        total_reward = 0.0
        terminated = False
        truncated = False

        try:

            while (
                not (terminated or truncated)
                and len(states) < max_steps
            ):

                states.append(
                    np.array(
                        state,
                        dtype=np.float32
                    ).copy()
                )

                action = int(
                    q_network.act(
                        state,
                        epsilon=0.0
                    )
                )

                actions.append(action)

                state, reward, terminated, truncated, _ = env.step(
                    action
                )

                total_reward += float(reward)

                cumulative_rewards.append(total_reward)

        finally:
            env.close()

        if not states:
            continue

        positions = np.array(
            [s[0] for s in states],
            dtype=np.float32
        )

        # Detect actual right-to-left movement.

        right_indices = np.where(
            positions >= 1.8
        )[0]

        right_then_left = False

        if len(right_indices) > 0:

            first_right = int(right_indices[0])

            left_indices = np.where(
                positions[first_right + 1:] <= -1.8
            )[0]

            right_then_left = len(left_indices) > 0

        movement_range = float(
            positions.max() - positions.min()
        )

        survived = len(states)

        score = (
            movement_range * 100
            + survived * 0.15
            + (500 if right_then_left else 0)
        )

        print(
            f"Seed {current_seed} | "
            f"Steps: {survived} | "
            f"Reward: {total_reward:.0f} | "
            f"Range: {movement_range:.2f} | "
            f"Right -> Left: {right_then_left}"
        )

        if score > best_score:

            best_score = score
            best_seed = current_seed
            best_right_then_left = right_then_left

            best_episode = {
                "states": states,
                "actions": actions,
                "cumulative_rewards": cumulative_rewards,
                "reward": total_reward,
                "steps": survived,
                "positions": positions,
                "movement_range": movement_range
            }

    if best_episode is None:

        raise RuntimeError(
            "No valid episode was generated."
        )

    # --------------------------------------------------------
    # SELECTED EPISODE
    # --------------------------------------------------------

    states = best_episode["states"]
    actions = best_episode["actions"]
    cumulative_rewards = best_episode["cumulative_rewards"]
    positions = best_episode["positions"]

    print("\n========== SELECTED EPISODE ==========")

    print(f"Selected seed: {best_seed}")
    print(f"Steps survived: {best_episode['steps']}")
    print(f"Total reward: {best_episode['reward']:.0f}")

    print(
        f"Position range: "
        f"{positions.min():.3f} to {positions.max():.3f}"
    )

    print(
        f"Right then left: {best_right_then_left}"
    )

    # --------------------------------------------------------
    # CREATE FRAMES
    # --------------------------------------------------------

    print("\n========== GENERATING GIF ==========")

    frames = []

    for i, state in enumerate(states):

        if (
            i % max(1, frame_skip) != 0
            and i != len(states) - 1
        ):
            continue

        frame = _draw_realistic_cartpole_frame(
            state=state,
            step=i,
            total_reward=cumulative_rewards[i],
            model_name=model_name,
            wheel_angle=i * 0.22,
            action=actions[i]
        )

        frames.append(frame)

    if not frames:

        raise RuntimeError(
            "No GIF frames were generated."
        )

    # --------------------------------------------------------
    # SAVE GIF
    # --------------------------------------------------------

    path = out / f"best_{model_name}_agent.gif"

    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=max(20, int(1000 / max(1, fps))),
        loop=0,
        optimize=True,
        disposal=2
    )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n========== FINAL GIF RESULTS ==========")

    print(f"Model: {model_name.upper()}")
    print(f"Selected seed: {best_seed}")
    print(f"Steps survived: {best_episode['steps']}")
    print(f"Total reward: {best_episode['reward']:.0f}")

    print(f"Left actions: {actions.count(0)}")
    print(f"Right actions: {actions.count(1)}")

    print(
        f"Movement range: {best_episode['movement_range']:.3f}"
    )

    print(f"Right then left: {best_right_then_left}")
    print(f"GIF frames: {len(frames)}")
    print(f"GIF saved: {path.resolve()}")

    return path