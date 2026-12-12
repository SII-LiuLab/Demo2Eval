// Null represents an unavailable measurement.
export const reconstructions = [
  { method: "RoLA", psnr: 13.53, ssim: 0.587, lpips: 0.506, dists: 0.206, iou: 0.232, displacement: 24.70, direction: 53.00, success: null },
  { method: "RoboSnap", psnr: 10.30, ssim: 0.483, lpips: 0.641, dists: 0.209, iou: 0.313, displacement: null, direction: null, success: null },
  { method: "GPT-6 Astra", psnr: 11.90, ssim: 0.515, lpips: 0.606, dists: 0.299, iou: 0.598, displacement: 11.17, direction: 81.30, success: 40 },
  { method: "WorldMirror", psnr: 13.57, ssim: 0.570, lpips: 0.427, dists: 0.168, iou: 0.469, displacement: 1.79, direction: 10.90, success: 100 },
  { method: "Demo2Eval", psnr: 13.94, ssim: 0.614, lpips: 0.395, dists: 0.178, iou: 0.742, displacement: 1.89, direction: 5.21, success: 100 },
];

// Each row contains task, synchronous SR (%) and
// asynchronous SR (%). Signed shifts are computed from the two reported rates.
export const taskRates = {
  "π0.5": [
    ["Make kong", 41.00, 73.00],
    ["Build tower", 56.00, 43.00],
    ["Conveyor pickup", 21.00, 8.00],
    ["Fold clothes (random)", 16.67, 10.00],
    ["Stack bowls (random)", 8.89, 15.56],
    ["Bottles into dustbin", 76.00, 70.00],
    ["General pickup", 17.00, 11.00],
    ["Cover blocks", 15.00, 9.00],
    ["Stack blocks", 18.00, 23.00],
    ["Fill pen holder", 7.00, 11.00],
    ["Sort nesting dolls", 8.89, 12.22],
    ["Fold clothes", 35.00, 38.00],
    ["Balls into vase", 26.00, 23.00],
    ["Store laptop/headphones", 7.00, 4.00],
    ["Insert tubes", 6.00, 5.00],
  ],
  OpenWAM: [
    ["Store laptop/headphones", 41.00, 18.00],
    ["Conveyor pickup", 40.00, 22.00],
    ["Make kong", 19.00, 36.00],
    ["Build tower", 67.00, 78.00],
    ["Pour liquid (random)", 12.22, 19.10],
    ["Bottles into dustbin", 97.00, 91.00],
    ["Stack blocks", 67.00, 72.00],
    ["Make toast", 24.00, 29.00],
    ["Fill pen holder", 14.00, 19.00],
    ["Hang mugs", 20.00, 15.56],
    ["Fold clothes", 76.00, 72.00],
    ["General pickup", 13.00, 9.00],
    ["Organize table", 11.00, 8.00],
    ["Pour liquid", 50.00, 47.00],
    ["Sort nesting dolls", 15.56, 17.78],
  ],
};

// D_sync is a mean absolute success-rate difference in percentage
// points over 15 tasks per model. Both models have equal weight.
export const conditions = [
  { name: "Async", align: false, pause: false, pi: 7.44, wam: 7.84, mean: 7.64 },
  { name: "Async + Align", align: true, pause: false, pi: 6.30, wam: 6.00, mean: 6.15 },
  { name: "Async + Pause", align: false, pause: true, pi: 7.64, wam: 5.76, mean: 6.70 },
  { name: "Async + Align + Pause", align: true, pause: true, pi: 6.99, wam: 4.29, mean: 5.64 },
];
