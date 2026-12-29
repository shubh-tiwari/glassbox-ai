# 51 · A whole image generator

A prompt goes in, and a picture comes out. Here you write the whole path: read the prompt, start with noise, clean it up step by step, and turn the result into pixels.

`draw_library` gives you 72 small pictures with captions such as "large ring top left". That is all the model knows. For so few pictures, the best possible denoiser can be calculated, so nothing has to be trained.

There is one large difference to a real model. Yours can only find pictures that are in its library. A real denoiser is a network that has seen millions of pictures, cannot store them all, and so learns to make new ones.

## Part 1: fewer numbers

Fill in `to_latent` and `to_picture` in `starter.py`. A picture has 256 pixels, but 40 numbers are enough to tell these apart. All the work happens on the short form.

## Part 2: the prompt

Fill in `read_prompt` and `fitting`. The prompt becomes a vector, and the vector decides which pictures count.

## Part 3: take the noise away

Fill in `add_noise` and `predict_clean`. In strong noise, many pictures are possible, and the best guess is a blurred mean of them all. With less noise, only one is left.

## Part 4: from prompt to picture

Fill in `guided` and `generate`. Each step goes only a part of the way, and then the denoiser looks again.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Draw a shape of your own in `draw_library` and give it a word.
- Start from a picture with half of the noise instead of pure noise. How much of it survives?
- Use a prompt that nothing fits, such as "circle cross". What does the model do, and what would a real one do?
- Replace `predict_clean` by a small network that you train (exercise 11 shows the loss).
