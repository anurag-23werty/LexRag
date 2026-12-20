"use client";
import { useSyncExternalStore } from "react";
import { newSession, read, write } from "./session";

export interface AuthConfig {
  projectId: string;
  apiKey: string;
  authDomain: string;
}
export interface Account {
  uid: string;
  name: string | null;
  email: string | null;
}
export interface Provider {
  signIn: () => Promise<void>;
  signOut: () => Promise<void>;
  token: () => Promise<string | null>;
  remove: () => Promise<void>;
}
/** "off": this server has no sign-in. "failed": it has, but it could not be loaded. */
export type AuthState = { status: "loading" | "off" | "failed" | "out" } | { status: "in"; account: Account };

// Remembers which account this browser's open conversation belongs to, so it is cleared when that account leaves.
const OWNER = "lexrag.owner";
let state: AuthState = { status: "loading" };
let provider: Provider | null = null;
let starting: Promise<void> | null = null;
let seen: string | null = null;
const listeners = new Set<() => void>();

function set(next: AuthState): void {
  state = next;
  listeners.forEach((f) => f());
}

function changed(account: Account | null): void {
  const before = seen ?? read(OWNER);
  seen = account?.uid ?? null;
  write(OWNER, seen);
  if (before && before !== seen) {
    // signed out in another tab, or a different account: nothing of the previous person may stay on screen
    newSession();
    location.reload();
    return;
  }
  set(account ? { status: "in", account } : { status: "out" });
}

function begin(): Promise<void> {
  starting ??= (async () => {
    try {
      const res = await fetch("/api/config");
      if (!res.ok) throw new Error(String(res.status));
      const { auth } = (await res.json()) as { auth: AuthConfig | null };
      if (!auth) return set({ status: "off" });
      const { start } = await import("./firebase");
      await new Promise<void>((known) => {
        provider = start(auth, (a) => {
          changed(a);
          known();
        });
      });
    } catch {
      starting = null; // the next request tries again
      set({ status: "failed" });
    }
  })();
  return starting;
}

const subscribe = (f: () => void) => {
  listeners.add(f);
  void begin();
  return () => void listeners.delete(f);
};
const LOADING: AuthState = { status: "loading" };
export const useAuth = () => useSyncExternalStore(subscribe, () => state, () => LOADING);

/** The header that proves who is asking. Visitors who never signed in here don't wait for Firebase. */
export async function authHeaders(): Promise<Record<string, string>> {
  if (state.status === "loading" || state.status === "failed") {
    if (!read(OWNER)) return {};
    await begin();
  }
  const token = await provider?.token();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export const signIn = () => provider?.signIn() ?? Promise.reject(new Error("not ready"));

function leave(): void {
  seen = null;
  write(OWNER, null);
  newSession();
}
export async function signOut(): Promise<void> {
  leave();
  await provider?.signOut();
}
/** After the server has deleted the data: remove the Firebase account too. False if Firebase wants a fresh sign-in first. */
export async function removeAccount(): Promise<boolean> {
  leave();
  try {
    await provider?.remove();
    return true;
  } catch {
    await provider?.signOut();
    return false;
  }
}
