import { readFile } from "node:fs/promises";
import { join } from "node:path";

import { NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET(_request: Request, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  if (!/^[a-f0-9-]{36}(_[a-z]+)?$/.test(id)) {
    return NextResponse.json({ error: "invalid replay id" }, { status: 400 });
  }
  try {
    const video = await readFile(join(process.cwd(), "outputs", "replays", `${id}.mp4`));
    return new NextResponse(new Uint8Array(video), {
      headers: {
        "Content-Type": "video/mp4",
        "Cache-Control": "private, max-age=3600",
      },
    });
  } catch {
    return NextResponse.json({ error: "replay not found" }, { status: 404 });
  }
}
