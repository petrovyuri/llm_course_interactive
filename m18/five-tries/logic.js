export function play(target, turns) {
  const lines = [];
  for (const n of turns.slice(0, 5)) {
    if (n === target) return [...lines, "Верно!"];
    lines.push(n < target ? "больше" : "меньше");
  }
  if (lines.length === 5) lines.push("Ответ: " + target);
  return lines;
}
