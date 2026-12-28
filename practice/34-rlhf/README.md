# 34 · Reward models and RLHF

Learn a score from people's choices, train toward it, and see how a good score turns into a bad goal.

## Part 1: the reward model

Fill in `choice_chance`, `reward_loss` and `fit_reward` in `starter.py`. The reward is a price for each feature of an answer. The tests check that you find the prices that made people choose.

## Part 2: train toward the reward

Fill in `policy_gradient`: answers that score above average become more likely, and moving away from the start costs something. Then `leashed_policy` gives the place where this training ends. One test trains with your gradient and expects to arrive exactly there.

## Part 3: PPO's safety belt

Fill in `ppo_loss`. It lets you reuse a batch of answers for several updates, without moving too far in one go.

## Part 4: no training at all

Fill in `best_of_n`: the chance of every answer if you write n and keep the one with the highest reward. The last tests show that a wrong reward does harm if you follow it too far.

## Run

```sh
pytest                          # your starter.py
PRACTICE_IMPL=solution pytest   # the reference answer
```

## Go further

- Let half of the pairs have equal length. What happens to the learned price of length if the simulated people like long answers?
- Reuse every batch for 4 updates, with and without the clip, and compare how far the policy moves.
- Add a value model that predicts the reward from the question. How much less noisy does the gradient get?
