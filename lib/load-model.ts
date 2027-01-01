import { readFileSync } from "node:fs";
import { parseModel } from "./engine";

const file = readFileSync("public/model.bin");

/** The trained model, read once at build time. Server only. */
export const model = parseModel(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength));
