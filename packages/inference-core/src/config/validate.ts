import type { ModelConfig, ValidationIssue, ValidationResult } from "@glassbox/shared-types";
import { CONTROL_RANGES, type Range } from "./ranges.js";

export function isPositiveInteger(value: number): boolean {
  return Number.isInteger(value) && value > 0;
}

/** Pushes an error if `value` is not an integer inside `range`. */
export function checkIntegerInRange(
  errors: ValidationIssue[],
  field: string,
  value: number,
  range: Range,
): void {
  if (!Number.isInteger(value)) {
    errors.push({ field, message: `${field} must be an integer (got ${value})` });
  } else if (value < range.min || value > range.max) {
    errors.push({
      field,
      message: `${field} must be between ${range.min} and ${range.max} (got ${value})`,
    });
  }
}

export function result(
  errors: ValidationIssue[],
  warnings: ValidationIssue[],
): ValidationResult {
  return errors.length === 0 ? { ok: true, warnings } : { ok: false, errors, warnings };
}

/** Validates a model configuration against simulator ranges and architectural invariants. */
export function validateModelConfig(model: ModelConfig): ValidationResult {
  const errors: ValidationIssue[] = [];
  const warnings: ValidationIssue[] = [];

  if (model.name.trim() === "") errors.push({ field: "name", message: "name must not be empty" });

  checkIntegerInRange(errors, "numLayers", model.numLayers, CONTROL_RANGES.numLayers);
  checkIntegerInRange(errors, "numHeads", model.numHeads, CONTROL_RANGES.numHeads);
  checkIntegerInRange(errors, "numKvHeads", model.numKvHeads, CONTROL_RANGES.numKvHeads);
  checkIntegerInRange(errors, "headDim", model.headDim, CONTROL_RANGES.headDim);
  checkIntegerInRange(
    errors,
    "maxContextLength",
    model.maxContextLength,
    CONTROL_RANGES.contextLength,
  );

  for (const field of ["hiddenSize", "intermediateSize", "vocabSize"] as const) {
    if (!isPositiveInteger(model[field])) {
      errors.push({ field, message: `${field} must be a positive integer (got ${model[field]})` });
    }
  }

  if (isPositiveInteger(model.numHeads) && isPositiveInteger(model.numKvHeads)) {
    if (model.numKvHeads > model.numHeads) {
      errors.push({
        field: "numKvHeads",
        message: `numKvHeads (${model.numKvHeads}) cannot exceed numHeads (${model.numHeads})`,
      });
    } else if (model.numHeads % model.numKvHeads !== 0) {
      errors.push({
        field: "numKvHeads",
        message: `numHeads (${model.numHeads}) must be divisible by numKvHeads (${model.numKvHeads}) so query heads share KV heads evenly`,
      });
    }
  }

  // Not an error: some real architectures decouple head size from hidden size.
  if (model.hiddenSize !== model.numHeads * model.headDim) {
    warnings.push({
      field: "hiddenSize",
      message: `hiddenSize (${model.hiddenSize}) != numHeads × headDim (${model.numHeads * model.headDim})`,
    });
  }

  return result(errors, warnings);
}
