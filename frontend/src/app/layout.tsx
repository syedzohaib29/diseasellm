import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Disease Detector | Symptom Checker",
  description:
    "AI-assisted symptom checker demo. Enter symptoms to get possible condition suggestions and next-step guidance.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
