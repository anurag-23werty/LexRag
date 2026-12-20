// The only file that touches Firebase. Loaded on demand, so visitors who never sign in don't download it.
import { initializeApp } from "firebase/app";
import { GoogleAuthProvider, deleteUser, getAuth, onAuthStateChanged, signInWithPopup, signOut } from "firebase/auth";
import type { Account, AuthConfig, Provider } from "./auth";

export function start(config: AuthConfig, onChange: (a: Account | null) => void): Provider {
  const auth = getAuth(initializeApp(config));
  onAuthStateChanged(auth, (u) => onChange(u && { uid: u.uid, name: u.displayName, email: u.email }));
  return {
    signIn: async () => {
      const google = new GoogleAuthProvider();
      google.setCustomParameters({ prompt: "select_account" });
      await signInWithPopup(auth, google);
    },
    signOut: () => signOut(auth),
    token: async () => (await auth.currentUser?.getIdToken()) ?? null,
    remove: async () => {
      if (auth.currentUser) await deleteUser(auth.currentUser);
    },
  };
}
