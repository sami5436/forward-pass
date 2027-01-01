// Packs the C++ output for the site: public/model.bin and one 1-bit PNG per map.
import { readFileSync, writeFileSync, readdirSync, mkdirSync } from "node:fs";
import { crc32, deflateSync } from "node:zlib";

const SIDE = 1000;
writeFileSync("public/model.bin", Buffer.concat([readFileSync("data/params.f32"), readFileSync("data/means.f32")]));

function chunk(type, body) {
  const head = Buffer.alloc(4);
  head.writeUInt32BE(body.length);
  const data = Buffer.concat([Buffer.from(type, "latin1"), body]);
  const sum = Buffer.alloc(4);
  sum.writeUInt32BE(crc32(data));
  return Buffer.concat([head, data, sum]);
}

mkdirSync("public/maps", { recursive: true });
for (const file of readdirSync("build").filter((f) => f.endsWith(".map"))) {
  const wrong = readFileSync(`build/${file}`);
  if (wrong.length !== SIDE * SIDE) throw new Error(`${file} is not ${SIDE} by ${SIDE}`);
  const stride = 1 + SIDE / 8;
  const rows = Buffer.alloc(stride * SIDE);
  for (let a = 0; a < SIDE; a++)
    for (let b = 0; b < SIDE; b++) if (wrong[a * SIDE + b]) rows[a * stride + 1 + (b >> 3)] |= 128 >> (b & 7);
  const header = Buffer.alloc(13);
  header.writeUInt32BE(SIDE, 0);
  header.writeUInt32BE(SIDE, 4);
  header[8] = 1; // bit depth
  header[9] = 3; // palette
  const png = Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk("IHDR", header),
    chunk("PLTE", Buffer.from([255, 255, 255, 216, 35, 42])),
    chunk("tRNS", Buffer.from([0, 255])),
    chunk("IDAT", deflateSync(rows, { level: 9 })),
    chunk("IEND", Buffer.alloc(0)),
  ]);
  writeFileSync(`public/maps/${file.replace(".map", ".png")}`, png);
  console.log(file, `${(png.length / 1024).toFixed(0)} KB`);
}
