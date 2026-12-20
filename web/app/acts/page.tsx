import type { Metadata } from "next";
import { Suspense } from "react";
import { Reader } from "./reader";

export const metadata: Metadata = { title: "Read the acts" };

export default function Page() {
  return (
    <Suspense>
      <Reader />
    </Suspense>
  );
}
