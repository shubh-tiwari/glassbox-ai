"""A whole image generator, from a prompt to a picture, small enough to solve exactly.

Fill in every TODO, then run pytest.
A picture has 16 x 16 pixels, from 0 (black) to 1 (white). The generator works on a short list of numbers instead, the
latent. Time runs from t = 1 (pure noise) to t = 0 (a clean picture).
"""

import numpy as np

SIDE = 16
WORDS = ["small", "large", "circle", "square", "cross", "ring", "top", "middle", "bottom", "left", "center", "right"]


def draw_library():
    """All 72 pictures the model knows, and their captions. Returns (pictures (72, 256), list of captions). Given."""
    y, x = np.mgrid[0:SIDE, 0:SIDE] + 0.5
    pictures, captions = [], []
    for size, radius in [("small", 2.6), ("large", 3.6)]:
        for shape in ["circle", "square", "cross", "ring"]:
            for row, cy in [("top", 4), ("middle", 8), ("bottom", 12)]:
                for column, cx in [("left", 4), ("center", 8), ("right", 12)]:
                    a, b = abs(x - cx), abs(y - cy)
                    far = np.hypot(a, b)
                    inside = {
                        "circle": far <= radius,
                        "square": np.maximum(a, b) <= radius,
                        "cross": (np.maximum(a, b) <= radius) & (np.minimum(a, b) <= 0.3 * radius),
                        "ring": (far <= radius + 0.3) & (far > radius - 1.2),
                    }[shape]
                    pictures.append(inside.astype(float).ravel())
                    captions.append(f"{size} {shape} {row} {column}")
    return np.array(pictures), captions


def fit_codec(pictures, numbers):
    """Learn to compress: the directions in which the pictures differ most. Given.

    Returns a dict: "mean" (256,), "rows" (numbers, 256), perpendicular and of length 1, and "scale", one number that
    makes the latents about as large as the noise.
    """
    mean = pictures.mean(axis=0)
    _, _, rows = np.linalg.svd(pictures - mean, full_matrices=False)
    rows = rows[:numbers]
    return {"mean": mean, "rows": rows, "scale": ((pictures - mean) @ rows.T).std()}


def to_latent(codec, pictures):
    """Compress. pictures: (n, 256). Subtract the mean, multiply with the rows, divide by the scale: (n, numbers)."""
    # TODO 1. Subtract codec["mean"], multiply with the rows (turned: .T), and divide by codec["scale"].
    raise NotImplementedError("to_latent")


def to_picture(codec, latents):
    """The decoder: `to_latent` backwards. Returns (n, 256), with all pixels cut off below 0 and above 1."""
    # TODO 2. Undo each step of to_latent, in reverse order. Then use np.clip.
    raise NotImplementedError("to_picture")


def read_prompt(prompt):
    """The text encoder: one number for each of WORDS, 1 if the prompt has that word, else 0. Unknown words are ignored."""
    # TODO 3. Split the prompt in lower case into words. For each word in WORDS, note 1.0 if it was said, else 0.0.
    raise NotImplementedError("read_prompt")


def fitting(prompt, captions):
    """How well does each picture fit the prompt? Returns (n,), adding up to 1.

    prompt: the vector of read_prompt. captions: one such vector for each picture, (n, words).
    The pictures that share the most words with the prompt get equal shares, and all others 0. An empty prompt fits all.
    """
    # TODO 4. captions @ prompt counts the shared words of every picture.
    # TODO 5. Mark the pictures that reach the highest count, and divide by how many there are.
    raise NotImplementedError("fitting")


def add_noise(clean, noise, t):
    """A mix on the straight line between a clean latent and noise: only clean at t = 0, only noise at t = 1."""
    # TODO 6. (1 - t) parts of the clean latent, and t parts of the noise.
    raise NotImplementedError("add_noise")


def predict_clean(x, t, latents, share):
    """The denoiser: which clean latent is hidden in the noisy x? Returns (numbers,), the best guess on average.

    x: (numbers,), made by add_noise with standard normal noise. latents: (n, numbers), all pictures. share: (n,), from
    fitting. A picture z is in there with chance share · e^(−|x − (1 − t) · z|² ÷ 2t²), scaled so that all add up to 1.
    The guess is the mean of the latents with these chances. Exponents can be large: subtract the largest one first.
    """
    # TODO 7. The squared distance from x to (1 - t) · z, for every latent z.
    # TODO 8. The exponents: -distance ÷ 2t², and -np.inf where the share is 0. Subtract the largest before np.exp.
    # TODO 9. Multiply with the shares, scale so that the chances add up to 1, and take the mean of the latents with them.
    raise NotImplementedError("predict_clean")


def guided(plain, prompted, scale):
    """Guidance: start at the guess without the prompt and go `scale` times the way to the guess with it."""
    # TODO 10. plain + scale · (prompted - plain).
    raise NotImplementedError("guided")


def generate(prompt, seed, steps=20, scale=1.0, numbers=40):
    """The whole path from a prompt to a picture. Returns a list with the latent before the first and after each step.

    Start with np.random.default_rng(seed).normal(size=numbers) at t = 1 and take equal steps down to t = 0. In each one:
    - guess the clean latent twice: with the shares of an empty prompt, and with those of the prompt
    - combine both guesses with `guided`
    - move toward the result: x + (dt ÷ t) · (guess − x). So the last step lands on it.
    """
    # TODO 11. Set up: the library, the codec, all latents, the vectors of all captions, and the shares for "" and for the prompt.
    # TODO 12. Start with noise. At step i the time is t = 1 - i / steps.
    # TODO 13. Guess twice, combine with guided, and move x by dt ÷ t of the way to the guess. Note x after each step.
    raise NotImplementedError("generate")
