import { data } from "./data.js";

// Вывод получен в Python. Для сравнения ниже нужны только шесть входов урока.
export function check(mode, method, sample) {
  const row = data.rows[mode][method];
  return {expected: data.rows[0][method].values[sample],
          output: row.values[sample] ?? null, status: row.status};
}
