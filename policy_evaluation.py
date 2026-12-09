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






def create_agent_gif(
    q_network,
    model_name="unknown",
    env_name="CartPole-v1",
    results_dir="results",
    seed=123,
    max_steps=500,
    fps=30,
    frame_skip=1,
):
    """Generate a GIF using the automatically selected DQN model."""

    import gymnasium as gym
    from PIL import Image, ImageDraw

    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)

    if q_network is None:
        raise ValueError("A trained Q-network must be provided.")

    q_network.eval()

    env = gym.make(env_name, render_mode="rgb_array")

    frames = []
    actions_history = []
    total_reward = 0
    steps = 0

    try:
        state, _ = env.reset(seed=seed)
        terminated = truncated = False

        while not (terminated or truncated) and steps < max_steps:

            if steps % frame_skip == 0:
                frame = env.render()

                if frame is not None:
                    frames.append(
                        Image.fromarray(frame).convert("RGB")
                    )

            action = int(q_network.act(state, epsilon=0.0))
            actions_history.append(action)

            state, reward, terminated, truncated, _ = env.step(action)

            total_reward += float(reward)
            steps += 1

        final_frame = env.render()

        if final_frame is not None:
            frames.append(
                Image.fromarray(final_frame).convert("RGB")
            )

    finally:
        env.close()

    if not frames:
        raise RuntimeError("No frames were rendered.")

    enhanced_frames = []

    for index, frame in enumerate(frames):

        frame = frame.resize(
            (900, 600),
            Image.Resampling.LANCZOS
        )

        draw = ImageDraw.Draw(frame)

        draw.rounded_rectangle(
            (20, 20, 310, 115),
            radius=14,
            fill=(20, 25, 35)
        )

        draw.text(
            (40, 38),
            f"BEST MODEL: {model_name.upper()}",
            fill=(255, 255, 255)
        )

        draw.text(
            (40, 70),
            f"STEP: {min(index * frame_skip, steps)} / {steps}",
            fill=(80, 220, 180)
        )

        enhanced_frames.append(frame)

    path = out / f"best_{model_name}_agent.gif"

    duration = max(20, int(1000 / fps))

    enhanced_frames[0].save(
        path,
        save_all=True,
        append_images=enhanced_frames[1:],
        duration=duration,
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
