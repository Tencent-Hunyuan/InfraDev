// One colour per model, the same in every chart.
export const modelColor: Record<string, string> = {
  "gpt-6-sol-xhigh": "#d97706",
  "gpt-5-6-sol-xhigh": "#1a1a1a",
  "glm-5-3-max": "#64748b",
  "hy4-preview-high": "#0053e0",
  "deepseek-v4-pro-0813-max": "#2ab9ff",
  "kimi-k3-max": "#1db171",
};

// Provider logos under public/logos/ (lobe-icons ones: see LICENSE.lobe-icons).
export const providerLogo: Record<string, string> = {
  OpenAI: "/logos/openai.svg",
  Tencent: "/logos/tencent-hy.svg",
  "Zhipu AI": "/logos/zhipu.svg",
  DeepSeek: "/logos/deepseek.svg",
  "Moonshot AI": "/logos/moonshot.svg",
};

// Pass rate to a fill between the page grey and the brand blue.
export function scoreFill(score: number | null): string {
  if (score == null) return "#f3f3f3";
  const a = [243, 243, 243];
  const b = [0, 83, 224];
  const t = Math.max(0, Math.min(1, score));
  const mix = a.map((x, i) => Math.round(x + (b[i] - x) * t));
  return `rgb(${mix[0]}, ${mix[1]}, ${mix[2]})`;
}
