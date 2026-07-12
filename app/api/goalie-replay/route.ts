import { execFile } from "node:child_process";
import { randomUUID } from "node:crypto";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { promisify } from "node:util";

import { NextResponse } from "next/server";

const run = promisify(execFile);
const LIMIT = 1.58;

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  const body = await request.json().catch(() => null);
  const goalieX = Number(body?.goalieX);
  if (!Number.isFinite(goalieX) || Math.abs(goalieX) > LIMIT) {
    return NextResponse.json({ error: "goalieX must be between -1.58 and 1.58" }, { status: 400 });
  }

  try {
    const cwd = process.cwd();
    const localPython = join(cwd, ".venv", "bin", "python");
    const python = process.env.PYTHON_BIN ?? (existsSync(localPython) ? localPython : "python3");
    const id = randomUUID();
    const videoPath = join(cwd, "outputs", "replays", `${id}.mp4`);
    const { stdout } = await run(
      python,
      ["src/goalie_demo.py", "--goalie-x", String(goalieX), "--video", videoPath],
      {
        cwd,
        timeout: 120000,
        maxBuffer: 8 * 1024 * 1024,
      },
    );
    const payload = JSON.parse(stdout.trim().split("\n").at(-1) ?? "{}");
    payload.videos = Object.fromEntries(
      Object.keys(payload.videos ?? {}).map((angle) => [angle, `/api/goalie-replay/video/${id}_${angle}`]),
    );
    return NextResponse.json(payload);
  } catch (error) {
    const message = error instanceof Error ? error.message : "MuJoCo CPU replay failed";
    return NextResponse.json({ error: `MuJoCo replay unavailable: ${message}` }, { status: 503 });
  }
}
