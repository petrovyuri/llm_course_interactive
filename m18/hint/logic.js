import { data } from "./data.js";

export function compare(value, target) {
  const hint = value < target ? "больше" : value > target ? "меньше" : "равно";
  const record = data.find(([x,y]) => value === x && target === y);
  return [hint, record?.[2] ?? null];
}
