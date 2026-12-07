import React, { createContext, useContext, useState } from "react";
export type ImageSession = { jobId: string; w: number; h: number; result: any; depth?: { w: number; h: number; data: Float32Array } } | null;
const Ctx = createContext<{ s: ImageSession; set: (s: ImageSession) => void }>({ s: null, set: () => {} });
export const SessionProvider = ({ children }: { children: React.ReactNode }) => { const [s, set] = useState<ImageSession>(null); return <Ctx.Provider value={{ s, set }}>{children}</Ctx.Provider>; };
export const useSession = () => useContext(Ctx);
