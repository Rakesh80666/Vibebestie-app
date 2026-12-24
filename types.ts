export type GenderTrack = "women" | "men";

export type LanguageCode =
  | "gu"
  | "hi"
  | "en"
  | "mr"
  | "ta"
  | "te"
  | "bn"
  | "pa"
  | "kn"
  | "ml";

export type BubbleId =
  | "occasion"
  | "shopping-check"
  | "saree-matcher"
  | "nail-mehndi"
  | "hair-beard";

export interface ColorSwatch {
  name: string;
  hex: string;
}

export interface SelfieAnalysis {
  bodyFrame: string;
  skinUndertone: string;
  bestColors: ColorSwatch[];
  styleNote: string;
}

export interface UserProfile {
  name: string;
  gender: GenderTrack;
  selfieUrl: string;
  analysis?: SelfieAnalysis;
}

export interface PairingItem {
  category: string;
  suggestion: string;
  colorHex: string;
}

export interface StylistResponse {
  headline: string;
  verdictBadge: string;
  recommendation: string;
  pairingItems: PairingItem[];
  avoidTip: string;
}
