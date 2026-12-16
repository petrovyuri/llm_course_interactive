import { data } from "./data.js";

export function targets(example, shift) {
  const {tokens, prefix} = data[example];
  const cutoff = prefix - 1 + shift;
  return tokens.slice(1).map((token, i) => i < cutoff ? "-100" : token);
}
