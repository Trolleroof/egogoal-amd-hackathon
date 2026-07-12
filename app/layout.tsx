import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  metadataBase: new URL(process.env.NEXT_PUBLIC_SITE_URL ?? "http://localhost:3000"),
  title: "MESSI | Motion Estimation for Soccer Skill Imitation",
  description: "From SoccerKicks annotations to a G1 penalty kick, verified in MuJoCo and tuned on AMD MI300X.",
  openGraph: {
    images: [
      {
        url: "/soccer-scene.png",
        width: 1280,
        height: 720,
        alt: "MuJoCo soccer scene with Unitree G1 and the goal",
      },
    ],
  },
  twitter: { card: "summary_large_image", images: ["/soccer-scene.png"] },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
