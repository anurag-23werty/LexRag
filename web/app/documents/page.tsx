import type { Metadata } from "next";
import { Documents } from "./documents";

export const metadata: Metadata = { title: "Your documents" };

export default function Page() {
  return <Documents />;
}
