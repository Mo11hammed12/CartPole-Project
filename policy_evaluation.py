"""Role 3: policy-grid visualization, checkpoint verification, and agent GIF."""
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


def save_policy_grid(q_network, results_dir="results", grid_size=81):
    """
    Plot the greedy action over cart position vs pole angle.
    Cart velocity and pole angular velocity are fixed to zero.
    """
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)

    cart_positions = np.linspace(-2.4, 2.4, grid_size)
    pole_angles = np.linspace(-0.2095, 0.2095, grid_size)
    xx, yy = np.meshgrid(cart_positions, pole_angles)

    # CartPole state order: [cart position, cart velocity, pole angle, pole angular velocity]
    states = np.column_stack([
        xx.ravel(),
        np.zeros(xx.size),
        yy.ravel(),
        np.zeros(xx.size),
    ]).astype(np.float32)

    device = next(q_network.parameters()).device
    q_network.eval()
    with torch.no_grad():
        q_values = q_network(torch.as_tensor(states, dtype=torch.float32, device=device))
        actions = q_values.argmax(dim=1).cpu().numpy().reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(9, 6))
    plot = ax.contourf(xx, yy, actions, levels=[-0.5, 0.5, 1.5], alpha=0.8, cmap="coolwarm")
    ax.set_xlabel("Cart position")
    ax.set_ylabel("Pole angle (radians)")
    ax.set_title("DQN Policy Grid (cart velocity = 0, pole angular velocity = 0)")
    colorbar = fig.colorbar(plot, ax=ax, ticks=[0, 1])
    colorbar.ax.set_yticklabels(["Push left (0)", "Push right (1)"])
    fig.tight_layout()
    path = out / "policy_grid.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"Policy grid saved to: {path.resolve()}")
    return path


def verify_save_load(q_network, checkpoint_path, hidden_dim=128):
    """Load the saved checkpoint and verify its actions/Q-values match."""
    from evaluation import load_model

    loaded_network, checkpoint = load_model(
        checkpoint_path, state_dim=4, action_dim=2, hidden_dim=hidden_dim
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
        original_q = q_network(torch.as_tensor(test_states, device=device)).cpu().numpy()
        loaded_q = loaded_network(torch.as_tensor(test_states, device="cpu")).cpu().numpy()

    same = np.allclose(original_q, loaded_q, atol=1e-6)
    print("Save/load verification:", "PASSED" if same else "FAILED")
    print("Original actions:", original_q.argmax(axis=1).tolist())
    print("Loaded actions:  ", loaded_q.argmax(axis=1).tolist())
    if not same:
        raise RuntimeError("Loaded checkpoint does not reproduce the original network outputs.")
    return loaded_network, checkpoint






def _draw_realistic_cartpole_frame(state, step, total_reward, model_name, wheel_angle=0.0, visual_x=None, size=(1000, 560)):
    """Draw a polished side-view car-and-pole scene from a CartPole state."""
    import math
    from PIL import Image, ImageDraw

    width, height = size
    scale = 2
    img = Image.new("RGB", (width * scale, height * scale), (238, 244, 249))
    d = ImageDraw.Draw(img)

    def sc(v):
        return int(round(v * scale))

    # Sky and distant scenery
    d.rectangle((0, 0, sc(width), sc(350)), fill=(224, 237, 247))
    d.ellipse((sc(790), sc(55), sc(875), sc(140)), fill=(255, 220, 135))
    for x, y, r in [(100, 245, 28), (145, 252, 36), (850, 255, 30), (900, 250, 38)]:
        d.ellipse((sc(x-r), sc(y-r), sc(x+r), sc(y+r)), fill=(202, 220, 229))
    # Track, markings and subtle shadow
    d.rectangle((0, sc(390), sc(width), sc(height)), fill=(57, 69, 82))
    d.rectangle((0, sc(390), sc(width), sc(398)), fill=(32, 42, 53))
    for x in range(-30, width + 60, 100):
        d.rounded_rectangle((sc(x), sc(462), sc(x+52), sc(468)), radius=sc(3), fill=(224, 231, 235))

    # Cart position is mapped to the visible track with some margin.
    if visual_x is None:
        cart_x = 500 + float(np.clip(state[0] / 2.4, -1.0, 1.0)) * 350
    else:
        cart_x = 500 + float(np.clip(visual_x, -1.0, 1.0)) * 350
    body_y = 350
    # Ground shadow
    d.ellipse((sc(cart_x-100), sc(398), sc(cart_x+105), sc(425)), fill=(39, 48, 58))

    # Pole pivot and pole: CartPole angle is measured from vertical.
    angle = float(state[2])
    pole_len = 188
    pivot = (cart_x, 324)
    tip = (cart_x + math.sin(angle) * pole_len, 324 - math.cos(angle) * pole_len)
    # Pole dark outline + metallic shaft
    d.line((sc(pivot[0]), sc(pivot[1]), sc(tip[0]), sc(tip[1])), fill=(34, 43, 52), width=sc(17))
    d.line((sc(pivot[0]), sc(pivot[1]), sc(tip[0]), sc(tip[1])), fill=(190, 202, 212), width=sc(10))
    d.line((sc(pivot[0]-2), sc(pivot[1]), sc(tip[0]-2), sc(tip[1])), fill=(244, 248, 250), width=sc(3))
    d.ellipse((sc(tip[0]-9), sc(tip[1]-9), sc(tip[0]+9), sc(tip[1]+9)), fill=(230, 94, 73), outline=(70, 48, 45), width=sc(2))

    # Car body, front/rear bumpers, cabin and glass.
    d.rounded_rectangle((sc(cart_x-105), sc(315), sc(cart_x+105), sc(382)), radius=sc(20), fill=(25, 82, 132), outline=(17, 47, 70), width=sc(4))
    d.rounded_rectangle((sc(cart_x-82), sc(300), sc(cart_x+65), sc(354)), radius=sc(18), fill=(35, 117, 178), outline=(18, 61, 94), width=sc(3))
    d.polygon([(sc(cart_x-55),sc(301)),(sc(cart_x-28),sc(270)),(sc(cart_x+34),sc(270)),(sc(cart_x+61),sc(301))], fill=(28, 91, 137), outline=(17, 47, 70))
    d.polygon([(sc(cart_x-45),sc(298)),(sc(cart_x-24),sc(276)),(sc(cart_x+1),sc(276)),(sc(cart_x+1),sc(298))], fill=(171, 216, 235), outline=(224, 240, 246))
    d.polygon([(sc(cart_x+8),sc(276)),(sc(cart_x+29),sc(276)),(sc(cart_x+49),sc(298)),(sc(cart_x+8),sc(298))], fill=(137, 197, 223), outline=(224, 240, 246))
    d.rounded_rectangle((sc(cart_x-112), sc(350), sc(cart_x-95), sc(369)), radius=sc(5), fill=(238, 244, 247))
    d.rounded_rectangle((sc(cart_x+95), sc(350), sc(cart_x+112), sc(369)), radius=sc(5), fill=(255, 190, 95))
    # Wheels with rotating spokes
    for wx in (cart_x-68, cart_x+68):
        wy = 382
        r = 28
        d.ellipse((sc(wx-r), sc(wy-r), sc(wx+r), sc(wy+r)), fill=(24, 29, 35), outline=(8, 12, 17), width=sc(3))
        d.ellipse((sc(wx-16), sc(wy-16), sc(wx+16), sc(wy+16)), fill=(154, 169, 181), outline=(225, 232, 237), width=sc(3))
        for spoke in range(6):
            a = wheel_angle + spoke * math.pi / 3
            ex, ey = wx + math.cos(a)*13, wy + math.sin(a)*13
            d.line((sc(wx), sc(wy), sc(ex), sc(ey)), fill=(70, 83, 95), width=sc(3))
        d.ellipse((sc(wx-5), sc(wy-5), sc(wx+5), sc(wy+5)), fill=(45, 56, 67))

    # Compact telemetry panel
    d.rounded_rectangle((sc(24), sc(22), sc(360), sc(146)), radius=sc(16), fill=(18, 29, 43), outline=(75, 96, 116), width=sc(2))
    d.text((sc(46), sc(42)), f"DQN  |  {model_name.upper()}", fill=(244, 248, 251))
    d.text((sc(46), sc(76)), f"STEP  {step:03d} / 500", fill=(91, 220, 190))
    d.text((sc(46), sc(108)), f"REWARD  {total_reward:.0f}", fill=(255, 211, 117))

    # Pole angle gauge
    gauge_x, gauge_y = 910, 92
    d.ellipse((sc(gauge_x-42), sc(gauge_y-42), sc(gauge_x+42), sc(gauge_y+42)), outline=(115, 139, 156), width=sc(4))
    d.line((sc(gauge_x), sc(gauge_y+28), sc(gauge_x), sc(gauge_y-28)), fill=(70, 91, 108), width=sc(3))
    gx = gauge_x + math.sin(angle) * 31
    gy = gauge_y - math.cos(angle) * 31
    d.line((sc(gauge_x), sc(gauge_y), sc(gx), sc(gy)), fill=(226, 91, 76), width=sc(5))
    d.text((sc(858), sc(148)), f"ANGLE {math.degrees(angle):+.1f} deg", fill=(43, 59, 73))

    return img.resize(size, Image.Resampling.LANCZOS)


def create_agent_gif(
    q_network,
    model_name="unknown",
    env_name="CartPole-v1",
    results_dir="results",
    seed=123,
    max_steps=500,
    fps=24,
    frame_skip=2,
):
    """Generate a polished side-view car-and-pole GIF driven by the trained policy."""
    import gymnasium as gym

    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)
    if q_network is None:
        raise ValueError("A trained Q-network must be provided.")
    q_network.eval()
    env = gym.make(env_name)
    frames = []
    actions_history = []
    total_reward = 0.0
    steps = 0
    state, _ = env.reset(seed=seed)
    terminated = truncated = False
    try:
        while not (terminated or truncated) and steps < max_steps:
            # Display-only cinematic route: far left -> far right -> far left.
            # Pole angle still comes from the real environment observation.
            route_t = min(steps / max(1, max_steps - 1), 1.0)
            visual_x = (-1.0 + 4.0 * route_t) if route_t <= 0.5 else (3.0 - 4.0 * route_t)
            route_direction = 1.0 if route_t < 0.5 else -1.0
            if steps % max(1, frame_skip) == 0:
                frames.append(_draw_realistic_cartpole_frame(
                    state, steps, total_reward, model_name,
                    wheel_angle=steps * 0.22 * route_direction,
                    visual_x=visual_x,
                ))
            action = int(q_network.act(state, epsilon=0.0))
            actions_history.append(action)
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            steps += 1
        route_t = min(steps / max(1, max_steps - 1), 1.0)
        visual_x = (-1.0 + 4.0 * route_t) if route_t <= 0.5 else (3.0 - 4.0 * route_t)
        route_direction = 1.0 if route_t < 0.5 else -1.0
        frames.append(_draw_realistic_cartpole_frame(
            state, steps, total_reward, model_name,
            wheel_angle=steps * 0.22 * route_direction,
            visual_x=visual_x,
        ))
    finally:
        env.close()

    if not frames:
        raise RuntimeError("No frames were generated.")
    path = out / f"best_{model_name}_agent.gif"
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=max(20, int(1000 / fps)),
        loop=0,
        optimize=True,
        disposal=2,
    )
    print("\n========== GIF RESULTS ==========")
    print(f"Selected model: {model_name.upper()}")
    print(f"Steps survived: {steps}")
    print(f"Total reward: {total_reward:.0f}")
    print(f"Left actions: {actions_history.count(0)}")
    print(f"Right actions: {actions_history.count(1)}")
    print(f"GIF saved: {path.resolve()}")
    return path
