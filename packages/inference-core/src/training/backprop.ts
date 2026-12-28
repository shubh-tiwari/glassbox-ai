import { seededRandom } from "../random.js";

/**
 * A small network and its backward pass, written out in full.
 *
 * Two inputs, `depth` hidden layers of four units, one output. A hidden layer computes
 *   z = W·h + b,  h' = f(z)        (with skip connections: h' = h + f(z), from the second layer on)
 * and the output is a plain weighted sum. The loss of one example is ½(output − target)².
 */
export type Activation = "sigmoid" | "tanh" | "relu";

export interface NetDesign {
  readonly depth: number;
  readonly activation: Activation;
  /** Starting weights are drawn from a normal distribution with standard deviation scale / √inputs. */
  readonly scale: number;
  readonly skip: boolean;
}

export interface Network {
  readonly design: NetDesign;
  /** weights[layer][unit][input]; the last layer is the output. */
  readonly weights: readonly (readonly (readonly number[])[])[];
  readonly biases: readonly (readonly number[])[];
}

export interface Example {
  readonly x: readonly number[];
  readonly y: number;
}

export interface Forward {
  /** values[0] is the input, values[l + 1] is what layer l puts out. */
  readonly values: readonly (readonly number[])[];
  /** Weighted sums, before the activation. */
  readonly sums: readonly (readonly number[])[];
  readonly output: number;
  readonly loss: number;
}

export interface Backward {
  /** blame[layer][unit]: how the loss changes with the value that unit puts out. */
  readonly blame: readonly (readonly number[])[];
  /** errors[layer][unit]: the same for its weighted sum, so blame × slope. */
  readonly errors: readonly (readonly number[])[];
  /** Same shape as the weights: how the loss changes with each one. */
  readonly weights: readonly (readonly (readonly number[])[])[];
  /** Gradients of the biases. They equal the errors. */
  readonly biases: readonly (readonly number[])[];
}

export const NET = { inputs: 2, width: 4 } as const;

/** Sixteen points on a grid. The target is +1 where both inputs have the same sign, −1 elsewhere: no straight line separates them. */
export const NET_EXAMPLES: readonly Example[] = [-0.9, -0.3, 0.3, 0.9].flatMap((a) => [-0.9, -0.3, 0.3, 0.9].map((b) => ({ x: [a, b], y: a * b > 0 ? 1 : -1 })));

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

export const activate = (f: Activation, z: number): number => (f === "relu" ? Math.max(0, z) : f === "tanh" ? Math.tanh(z) : sigmoid(z));

export function slope(f: Activation, z: number): number {
  if (f === "relu") return z > 0 ? 1 : 0;
  if (f === "tanh") return 1 - Math.tanh(z) ** 2;
  const s = sigmoid(z);
  return s * (1 - s);
}

/** The first layer turns 2 numbers into 4, so there is nothing of the same size to add. The output has no skip either. */
export const hasSkip = (design: NetDesign, layer: number): boolean => design.skip && layer > 0 && layer < design.depth;

export function createNetwork(design: NetDesign, seed: number): Network {
  const random = seededRandom(seed);
  const normal = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
  const sizes = [NET.inputs, ...Array.from({ length: design.depth }, () => NET.width), 1];
  const weights = sizes.slice(1).map((units, l) => Array.from({ length: units }, () => Array.from({ length: sizes[l]! }, () => (normal() * design.scale) / Math.sqrt(sizes[l]!))));
  return { design, weights, biases: weights.map((layer) => layer.map(() => 0)) };
}

export function forward(net: Network, example: Example): Forward {
  const { depth, activation } = net.design;
  const values: (readonly number[])[] = [example.x];
  const sums: number[][] = [];
  net.weights.forEach((layer, l) => {
    const h = values[l]!;
    const z = layer.map((row, j) => row.reduce((sum, w, i) => sum + w * h[i]!, net.biases[l]![j]!));
    sums.push(z);
    values.push(l === depth ? z : z.map((s, j) => activate(activation, s) + (hasSkip(net.design, l) ? h[j]! : 0)));
  });
  const output = sums[depth]![0]!;
  return { values, sums, output, loss: (output - example.y) ** 2 / 2 };
}

/** The chain rule from the loss back to every weight. Each layer reuses the errors of the layer after it. */
export function backward(net: Network, example: Example, pass: Forward): Backward {
  const { depth, activation } = net.design;
  const blame: number[][] = [];
  const errors: number[][] = [];
  blame[depth] = errors[depth] = [pass.output - example.y];
  for (let l = depth - 1; l >= 0; l--) {
    const next = net.weights[l + 1]!;
    blame[l] = pass.sums[l]!.map((_, i) => {
      let sum = hasSkip(net.design, l + 1) ? blame[l + 1]![i]! : 0;
      for (let j = 0; j < next.length; j++) sum += errors[l + 1]![j]! * next[j]![i]!;
      return sum;
    });
    errors[l] = blame[l]!.map((b, i) => b * slope(activation, pass.sums[l]![i]!));
  }
  return { blame, errors, biases: errors, weights: errors.map((layer, l) => layer.map((e) => pass.values[l]!.map((h) => e * h))) };
}

/** The same slope without any calculus: nudge one weight both ways and see how the loss changes. */
export function nudge(net: Network, example: Example, layer: number, unit: number, input: number, by = 1e-4): number {
  const loss = (d: number) => forward({ ...net, weights: net.weights.map((w, l) => (l !== layer ? w : w.map((row, j) => (j !== unit ? row : row.map((v, i) => (i === input ? v + d : v)))))) }, example).loss;
  return (loss(by) - loss(-by)) / (2 * by);
}

/** Mean loss and mean gradient over a set of examples. */
export function batchGradient(net: Network, examples: readonly Example[]): { readonly loss: number; readonly gradient: Pick<Backward, "weights" | "biases"> } {
  const weights = net.weights.map((layer) => layer.map((row) => row.map(() => 0)));
  const biases = net.biases.map((layer) => layer.map(() => 0));
  let loss = 0;
  for (const example of examples) {
    const pass = forward(net, example);
    const back = backward(net, example, pass);
    loss += pass.loss / examples.length;
    weights.forEach((layer, l) => layer.forEach((row, j) => {
      biases[l]![j]! += back.biases[l]![j]! / examples.length;
      row.forEach((_, i) => (row[i]! += back.weights[l]![j]![i]! / examples.length));
    }));
  }
  return { loss, gradient: { weights, biases } };
}

/** One step of gradient descent: every weight moves against its gradient. */
export function descend(net: Network, gradient: Pick<Backward, "weights" | "biases">, rate: number): Network {
  return {
    design: net.design,
    weights: net.weights.map((layer, l) => layer.map((row, j) => row.map((w, i) => w - rate * gradient.weights[l]![j]![i]!))),
    biases: net.biases.map((layer, l) => layer.map((b, j) => b - rate * gradient.biases[l]![j]!)),
  };
}

/** Mean loss before each step, then after the last one. Training that blows up stops early, at Infinity. */
export function trainNetwork(net: Network, rate: number, steps: number, examples: readonly Example[] = NET_EXAMPLES): { readonly losses: readonly number[]; readonly net: Network } {
  const losses: number[] = [];
  for (let step = 0; step <= steps; step++) {
    const { loss, gradient } = batchGradient(net, examples);
    if (!Number.isFinite(loss) || loss > 1e6) return { losses: [...losses, Infinity], net };
    losses.push(loss);
    if (step < steps) net = descend(net, gradient, rate);
  }
  return { losses, net };
}

/** Typical size (root mean square) of one weight's gradient in every layer, over single examples. */
export function gradientSizes(net: Network, examples: readonly Example[] = NET_EXAMPLES): readonly number[] {
  const squares = net.weights.map(() => 0);
  for (const example of examples) {
    backward(net, example, forward(net, example)).weights.forEach((layer, l) => layer.forEach((row) => row.forEach((g) => (squares[l]! += g * g))));
  }
  return squares.map((s, l) => Math.sqrt(s / (examples.length * net.weights[l]!.length * net.weights[l]![0]!.length)));
}

export const countWeights = (net: Network): number => net.weights.reduce((sum, layer) => sum + layer.length * (layer[0]!.length + 1), 0);
