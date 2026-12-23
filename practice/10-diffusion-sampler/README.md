# 10 · Diffusion sampler

An image model generates by starting from noise and following a direction field to a clean result. Write the part that follows it.

To keep it small, the "images" are 2D points and the "dataset" is four round blobs. For this data the perfect denoiser has a formula, `velocity`, which is written for you. Every error you see comes from your sampler.

## Part 1: Euler

Fill in `euler` in `starter.py`.

```
x_next = x − dt × velocity(x, t)          from t = 1 (noise) to t = 0 (data)
```

Try it with one step: every point lands at (0, 0), the average of the data and far from any blob. In images, that average is a blur.

## Part 2: Heun

Fill in `heun`. It looks ahead, then steps with the average of two velocities. That costs two evaluations per step, but each step is far more accurate. A test checks that 5 Heun steps beat 10 Euler steps, for the same amount of work.

## Part 3: guidance

Fill in `guided`, which is classifier-free guidance:

```
v = v_without_prompt + scale × (v_with_prompt − v_without_prompt)
```

Scale 0 ignores the prompt, 1 follows it, and larger values exaggerate it.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Plot the paths of 50 points from noise to data.
- Use uneven steps, small near t = 0 where the field changes quickly.
- Raise the guidance scale to 10 and see where the points end up.
