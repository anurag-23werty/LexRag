import type { Metadata } from "next";
import { Results } from "./results";

export const metadata: Metadata = { title: "Test results" };

export default function Page() {
  return <Results />;
}
