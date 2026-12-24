import express from "express";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import dotenv from "dotenv";
import { GoogleGenAI, ThinkingLevel, Type } from "@google/genai";

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PRIMARY_MODEL = "gemini-4-hydrogen";
const FALLBACK_MODEL = "gemini-3.1-flash-lite";
const ASHKA_PRIMARY_MODEL = "gemini-4-hydrogen";
const ASHKA_FALLBACK_MODEL = "gemini-3.1-flash-lite";

interface CachedTtsEntry {
  audioBase64: string;
  mimeType: string;
  voice: string;
  model: string;
}

const serverTtsCache = new Map<string, CachedTtsEntry>();
const inflightServerTts = new Map<string, Promise<CachedTtsEntry | null>>();
const modelCooldownUntil = new Map<string, number>();

function getPostTryOnNextQuestion(language: string): string {
  if (language === "gu") {
    return "શું આપણે બીજો કલર કે સ્ટાઇલ ટ્રાય કરીએ?";
  }
  if (language === "hi") {
    return "क्या हम दूसरा रंग या स्टाइल ट्राई करें?";
  }
  if (language === "mr") {
    return "आपण दुसरा रंग किंवा स्टाईल ट्राय करूया का?";
  }
  return "Should we try another color or style?";
}

function getAiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === "MY_GEMINI_API_KEY") {
    return null;
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        "User-Agent": "aistudio-build",
      },
    },
  });
}

function getTtsAiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === "MY_GEMINI_API_KEY") {
    return null;
  }
  return new GoogleGenAI({
    apiKey,
    apiVersion: "v1beta",
    httpOptions: {
      headers: {
        "User-Agent": "aistudio-build",
      },
    },
  });
}

function stripBase64Header(dataUrl: string): { mimeType: string; data: string } {
  const match = dataUrl.match(/^data:(image\/[a-zA-Z0-9.+-]+);base64,(.+)$/);
  if (match) {
    return { mimeType: match[1], data: match[2] };
  }
  return { mimeType: "image/jpeg", data: dataUrl };
}

function toInlineImagePart(
  dataUrl?: string
): { inlineData: { mimeType: string; data: string } } | null {
  if (!dataUrl || typeof dataUrl !== "string") return null;
  const { mimeType, data } = stripBase64Header(dataUrl.trim());
  if (!data || data.length < 64) return null;
  return { inlineData: { mimeType, data } };
}

function isOverloadOrTransientError(error: unknown): boolean {
  const msg = error instanceof Error ? error.message.toLowerCase() : String(error).toLowerCase();
  return (
    msg.includes("503") ||
    msg.includes("429") ||
    msg.includes("unavailable") ||
    msg.includes("overload") ||
    msg.includes("high demand") ||
    msg.includes("resource_exhausted")
  );
}

function isInvalidImageError(error: unknown): boolean {
  const msg = error instanceof Error ? error.message.toLowerCase() : String(error).toLowerCase();
  return msg.includes("unable to process input image") || msg.includes("invalid_argument");
}

function stripInlineImageParts(
  contents: Parameters<GoogleGenAI["models"]["generateContent"]>[0]["contents"]
): Parameters<GoogleGenAI["models"]["generateContent"]>[0]["contents"] | null {
  if (contents && typeof contents === "object" && !Array.isArray(contents) && "parts" in contents) {
    const textOnlyParts = (contents.parts as Array<{ text?: string }>).filter(
      (part) => typeof part?.text === "string" && part.text.trim().length > 0
    );
    if (textOnlyParts.length > 0) {
      return { parts: textOnlyParts };
    }
  }
  return null;
}

async function generateWithFallback(
  ai: GoogleGenAI,
  contents: Parameters<GoogleGenAI["models"]["generateContent"]>[0]["contents"],
  config: Parameters<GoogleGenAI["models"]["generateContent"]>[0]["config"]
) {
  try {
    return await ai.models.generateContent({
      model: PRIMARY_MODEL,
      contents,
      config,
    });
  } catch (err) {
    if (isInvalidImageError(err)) {
      const textOnly = stripInlineImageParts(contents);
      if (textOnly) {
        console.info("Retrying without unreadable image input on primary model.");
        return await ai.models.generateContent({
          model: PRIMARY_MODEL,
          contents: textOnly,
          config,
        });
      }
    }
    if (isOverloadOrTransientError(err)) {
      console.info("Primary model busy (503/429); switching to fallback model.");
      return await ai.models.generateContent({
        model: FALLBACK_MODEL,
        contents,
        config,
      });
    }
    throw err;
  }
}

async function generateAshkaWithFallback(
  ai: GoogleGenAI,
  contents: Parameters<GoogleGenAI["models"]["generateContent"]>[0]["contents"],
  config: Parameters<GoogleGenAI["models"]["generateContent"]>[0]["config"]
) {
  const modelsToTry = Array.from(
    new Set([ASHKA_PRIMARY_MODEL, ASHKA_FALLBACK_MODEL, "gemini-3.5-flash-lite"])
  );
  let activeContents = contents;
  let lastError: unknown = null;

  for (const model of modelsToTry) {
    try {
      const textOnlyConfig = model === "gemini-3.5-flash-lite" && config
        ? { ...config, thinkingConfig: undefined }
        : config;
      return await ai.models.generateContent({
        model,
        contents: activeContents,
        config: textOnlyConfig,
      });
    } catch (err) {
      lastError = err;
      if (isInvalidImageError(err)) {
        const stripped = stripInlineImageParts(activeContents);
        if (stripped) {
          activeContents = stripped;
          try {
            return await ai.models.generateContent({
              model,
              contents: activeContents,
              config: model === "gemini-3.5-flash-lite" && config ? { ...config, thinkingConfig: undefined } : config,
            });
          } catch (retryErr) {
            lastError = retryErr;
          }
        }
      }
      console.info(`Switching from ${model} to next available model...`);
    }
  }
  throw lastError;
}

function isExplicitQueenTvRequest(text: string): boolean {
  const normalized = text.trim().toLowerCase();
  if (!normalized) return false;

  const isNegative =
    normalized.includes("નથી") ||
    normalized.includes("નહિ") ||
    normalized.includes("નહીં") ||
    normalized.includes("ના") ||
    normalized.includes("नहीं") ||
    normalized.includes("नाही") ||
    /\b(no|not|don't|dont|never|stop)\b/i.test(normalized);
  if (isNegative) return false;

  if (
    normalized.includes("queen tv") ||
    normalized.includes("ક્વીન ટીવી") ||
    normalized.includes("क्वीन टीवी")
  ) {
    return true;
  }

  return (
    normalized.includes("વિડીયો") ||
    normalized.includes("વીડિયો") ||
    normalized.includes("વીડીયો") ||
    normalized.includes("વિડિયો") ||
    normalized.includes("वीडियो") ||
    normalized.includes("व्हिडिओ") ||
    /\b(video|runway|reel)\b/i.test(normalized)
  );
}

function isFinalLookApproval(text: string): boolean {
  const normalized = text.trim().toLowerCase();
  if (!normalized) return false;
  return (
    normalized.includes("ફાઈનલ") ||
    normalized.includes("ફાઇનલ") ||
    normalized.includes("ગમ્યું") ||
    normalized.includes("ગમે છે") ||
    normalized.includes("પસંદ") ||
    normalized.includes("મસ્ત") ||
    normalized.includes("તૈયાર") ||
    normalized.includes("फाइनल") ||
    normalized.includes("पसंद") ||
    normalized.includes("अच्छा लगा") ||
    normalized.includes("आवडलं") ||
    /\b(final|finalize|love it|loved it|perfect|ready|keep this|this one|awesome)\b/i.test(
      normalized
    )
  );
}

function isTryAnotherOutfit(text: string): boolean {
  const normalized = text.trim().toLowerCase();
  if (!normalized) return false;
  // Never treat positive getting-ready replies or negations as "try another outfit"
  if (
    normalized.includes("તૈયાર") ||
    normalized.includes("આગળ") ||
    normalized.includes("ગમ્યો") ||
    normalized.includes("ગમ્યું") ||
    normalized.includes("પસંદ") ||
    normalized.includes("શરૂ") ||
    normalized.includes("નથી") ||
    normalized.includes("નહિ") ||
    normalized.includes("નહીં") ||
    normalized.includes("तैयार") ||
    normalized.includes("आगे") ||
    normalized.includes("नहीं") ||
    /\b(no|not|get ready|start|keep|next step|yes)\b/i.test(normalized)
  ) {
    return false;
  }
  if (/[?]|શું|કયો|કયા|કઈ|કેવો|કેવી|क्या|कौन|कैसे|what|which|how/i.test(normalized)) {
    return false;
  }
  return (
    normalized.includes("બીજા કપડા") ||
    normalized.includes("બીજા કપડાં") ||
    normalized.includes("બીજો ડ્રેસ") ||
    normalized.includes("બીજા ડ્રેસ") ||
    normalized.includes("કપડા બદલ") ||
    normalized.includes("કપડાં બદલ") ||
    normalized.includes("ડ્રેસ બદલ") ||
    normalized.includes("બીજા ટ્રાય") ||
    normalized.includes("બીજો ટ્રાય") ||
    normalized.includes("दूसरे कपड़े") ||
    normalized.includes("दूसरा ड्रेस") ||
    normalized.includes("दूसरी ड्रेस") ||
    normalized.includes("कपड़े बदल") ||
    normalized.includes("दुसरे कपडे") ||
    normalized.includes("दुसरा ड्रेस") ||
    /\b(try another|change outfit|change dress|change clothes|different outfit|new outfit|another dress)\b/i.test(
      normalized
    )
  );
}

function buildFinalCelebrationFallback(
  gender: "women" | "men",
  name: string,
  language: string
) {
  const star =
    name && name !== "Friend"
      ? name
      : language === "en"
      ? "bestie"
      : language === "hi"
      ? "दोस्त"
      : "દોસ્ત";
  const nextQ = getPostTryOnNextQuestion(language);

  if (language === "hi") {
    const shayari = `चाँद भी आज शरमा जाए तुम्हारी इस अदा पर ${star}, हर निगाह बस ठहर जाए तुम्हारी चमकती मुस्कान पर!`;
    const tip =
      gender === "men"
        ? " बस क्लीन शार्प बियर्ड, क्लासिक वॉच और हल्का वुडी परफ्यूम लगा लो—शादी या रिसेप्शन में तुम पूरे शो-स्टॉपर लगोगे!"
        : " बस हल्का रोज़-ग्लो ब्लश, कंगन-झुमके और मैचिंग लिप शेड जोड़ लो—फेस्टिव या वेडिंग नाइट में तुम पूरी क्वीन लगोगी!";
    return {
      replyText: `${shayari}${tip} ${nextQ}`,
      consultationCompleted: false,
      isFinalCelebration: true,
      openQueenTv: false,
    };
  }

  if (language !== "gu") {
    const shayari = `Even the evening stars pause to admire your radiant grace, ${star}—this look was truly crafted for your glow!`;
    const tip =
      gender === "men"
        ? " Add a crisp watch, clean grooming finish, and structured loafers for wedding receptions or evening celebrations."
        : " Pair it with warm champagne-gold earrings, soft waves, and a rose-nude lip glow for festive evenings.";
    return {
      replyText: `${shayari}${tip} ${nextQ}`,
      consultationCompleted: false,
      isFinalCelebration: true,
      openQueenTv: false,
    };
  }

  const shayariGu = `ચાંદની પણ આજે ઝાંખી લાગે ${star} તારા આ રોયલ અંદાજ સામે, દરેક નજર બસ થંભી જાય તારી મનમોહક મુસ્કાન સામે!`;
  const tipGu =
    gender === "men"
      ? " બસ શાર્પ ગ્રૂમિંગ, ક્લાસિક વોચ અને હળવું પરફ્યુમ લગાવી દે—લગ્ન કે પાર્ટીમાં તું પૂરો શો-સ્ટોપર લાગીશ!"
      : " બસ હળવો પીચ બ્લશ, કુંદન કે પર્લ ઝૂમખા અને રોઝ-ન્યુડ લિપ શેડ લગાવી દે—ફેસ્ટિવ કે વેડિંગમાં તું પૂરી ક્વીન લાગીશ!";

  return {
    replyText: `${shayariGu}${tipGu} ${nextQ}`,
    consultationCompleted: false,
    isFinalCelebration: true,
    openQueenTv: false,
  };
}

function buildStepByStepChatFallback(
  step: number,
  userMessage: string,
  hasOutfitOrTryOn: boolean,
  gender: "women" | "men",
  name: string,
  language: string
) {
  const star =
    name && name !== "Friend"
      ? name
      : language === "en"
      ? "bestie"
      : language === "hi"
      ? "दोस्त"
      : "દોસ્ત";

  if (!hasOutfitOrTryOn) {
    if (language === "hi") {
      return {
        replyText: `वाह ${star}! तुम्हारे फेस और स्किन टोन के हिसाब से रोज़-गोल्ड, शैम्पेन आइवरी या डीप वाइन शेड्स कमाल खिलेंगे—नीचे से अपनी ड्रेस की फोटो दिखाओ ताकि हम ट्राई-ऑन करके पूरा लुक सेट करें!`,
        consultationCompleted: false,
        nextStylingStep: 0,
        openQueenTv: false,
      };
    }
    if (language === "mr") {
      return {
        replyText: `वा ${star}! तुझ्या स्किन टोनवर रोज़-गोल्ड आणि डीप वाईन शेड्स खूप सुंदर खुलतील—खाली कपड्यांचा फोटो अपलोड कर म्हणजे आपण परफेक्ट लूक सेट करूया!`,
        consultationCompleted: false,
        nextStylingStep: 0,
        openQueenTv: false,
      };
    }
    if (language !== "gu") {
      return {
        replyText: `Hey ${star}! Warm rose-gold, champagne ivory, or deep royal wine tones flatter your features naturally—upload an outfit photo below and let's style it together!`,
        consultationCompleted: false,
        nextStylingStep: 0,
        openQueenTv: false,
      };
    }
    return {
      replyText: `વાહ ${star}! તારી સ્કિન ટોન પર રોઝ-ગોલ્ડ, શેમ્પેઇન આઇવરી કે ડીપ વાઇન શેડ્સ કમાલ લાગે છે—નીચે 'કપડાનો ફોટો અપલોડ કરો' પરથી કપડાં બતાવ એટલે આપણે પરફેક્ટ લુક સેટ કરીએ!`,
      consultationCompleted: false,
      nextStylingStep: 0,
      openQueenTv: false,
    };
  }

  // Step 1 -> Step 2: Hairstyle discussion
  if (step <= 1) {
    if (language === "hi") {
      return {
        replyText:
          gender === "men"
            ? `वाह ${star}! अब इस लुक पर हेयरस्टाइल और दाढ़ी कैसी रखनी है—क्लीन साइड-पार्ट के साथ शार्प बियर्ड रखें या थोड़ा टेक्सचर्ड वॉल्यूम अच्छा लगेगा? तुम्हें क्या ज़्यादा पसंद है?`
            : `अब इस लहंगे/ड्रेस पर हेयरस्टाइल कैसी करनी है ${star}? बाल खुले सॉफ्ट कर्ल्स रखने हैं या फिर गजरे के साथ हल्का जूड़ा (Bun) अच्छा लगेगा? तुझे क्या ज़्यादा पसंद है?`,
        consultationCompleted: false,
        nextStylingStep: 2,
        openQueenTv: false,
      };
    }
    if (language === "mr") {
      return {
        replyText:
          gender === "men"
            ? `वा ${star}! आता या लूकवर हेअरस्टाईल आणि दाढी कशी ठेवायची—क्लीन साईड-पार्ट आणि शार्प बिअर्ड की टेक्सचर्ड व्हॉल्यूम लूक? तुला काय जास्त आवडेल?`
            : `आता या ड्रेसवर हेअरस्टाईल कशी करायची ${star}? केस मोकळे सॉफ्ट कर्ल्स ठेवायचे की गजऱ्यासह सुंदर अंबाडा (Bun) जास्त छान दिसेल? तुला काय जास्त आवडतं?`,
        consultationCompleted: false,
        nextStylingStep: 2,
        openQueenTv: false,
      };
    }
    if (language !== "gu") {
      return {
        replyText:
          gender === "men"
            ? `Yay ${star}! Now let's decide on your hairstyle and grooming for this outfit—would you prefer a crisp side-part with a sharp beard, or soft textured volume? Which vibe do you like more?`
            : `Now let's style your hair for this outfit ${star}! Would you like soft open curls, or a graceful low bun with fresh gajra flowers? Which one do you love more?`,
        consultationCompleted: false,
        nextStylingStep: 2,
        openQueenTv: false,
      };
    }
    return {
      replyText:
        gender === "men"
          ? `ચાલ ${star}, હવે આ લુક પર હેરસ્ટાઇલ અને દાઢી કેવી રાખવી છે? ક્લીન સાઇડ-પાર્ટ સાથે શાર્પ બિયર્ડ રાખવી છે કે પછી ટેક્સ્ચર્ડ વોલ્યુમ હેર વધારે સારા લાગશે? તને શું વધારે ગમે છે?`
          : `હવે આ ચણિયાચોળી/ડ્રેસ પર હેરસ્ટાઇલ કેવી કરવી છે? વાળ ખુલ્લા સોફ્ટ કર્લ્સ રાખવા છે કે પછી ગજરા સાથે હળવો અંબોડો (Bun) સારો લાગશે? તને શું વધારે ગમે છે?`,
      consultationCompleted: false,
      nextStylingStep: 2,
      openQueenTv: false,
    };
  }

  // Step 2 -> Step 3: Jewelry / Accessories discussion
  if (step === 2) {
    const choiceNote = userMessage.trim() ? ` (${userMessage.trim().slice(0, 35)})` : "";
    if (language === "hi") {
      return {
        replyText:
          gender === "men"
            ? `बढ़िया${choiceNote}! अब इस पर एक्सेसरीज़ कैसी रखनी हैं—रॉयल गोल्ड ब्रूच और क्लासिक वॉच पहननी है या फिर सिंपल और एलिगेंट रखना है?`
            : `बढ़िया${choiceNote}! अब इस पर ज्वेलरी कैसी रखनी है—हेवी चोकर सेट और झुमके पहनने हैं या फिर सिंपल और एलिगेंट रखना है?`,
        consultationCompleted: false,
        nextStylingStep: 3,
        openQueenTv: false,
      };
    }
    if (language === "mr") {
      return {
        replyText:
          gender === "men"
            ? `मस्त${choiceNote}! आता यावर अ‍ॅक्सेसरीज कशा ठेवायच्या—रॉयल गोल्ड ब्रूच आणि क्लासिक घड्याळ की सिंपल आणि एलिगंट लूक?`
            : `मस्त${choiceNote}! आता यावर दागिने कसे ठेवायचे—हेवी चोकर सेट आणि झुमके घालायचे की सिंपल आणि एलिगंट ठेवायचे?`,
        consultationCompleted: false,
        nextStylingStep: 3,
        openQueenTv: false,
      };
    }
    if (language !== "gu") {
      return {
        replyText:
          gender === "men"
            ? `Awesome${choiceNote}! Next, how should we style your accessories—a royal brooch and classic watch, or keep it sleek and minimal?`
            : `Lovely${choiceNote}! Now how should we pick your jewelry—a statement choker set with jhumkas, or keep it light and elegant?`,
        consultationCompleted: false,
        nextStylingStep: 3,
        openQueenTv: false,
      };
    }
    return {
      replyText:
        gender === "men"
          ? `સરસ${choiceNote}! હવે આના પર એક્સેસરીઝ કેવી રાખવી છે—રોયલ ગોલ્ડ બ્રૂચ અને ક્લાસિક વોચ પહેરવી છે કે પછી સિમ્પલ અને એલિગન્ટ રાખવું છે?`
          : `સરસ! હવે આના પર જ્વેલરી કેવી રાખવી છે—હેવી ચોકર સેટ અને ઝુમકા પહેરવા છે કે પછી સિમ્પલ અને એલિગન્ટ રાખવું છે?`,
      consultationCompleted: false,
      nextStylingStep: 3,
      openQueenTv: false,
    };
  }

  // Step 3 -> Step 4: Mehndi, Makeup & Footwear discussion
  if (step === 3) {
    if (language === "hi") {
      return {
        replyText:
          gender === "men"
            ? `कमाल लगेगा ${star}! अब ग्रूमिंग और फुटवेयर की बात करें—हल्का फ्रेश ग्लो, क्लासी वुडी परफ्यूम और पैरों में रॉयल मोजरी या टैन लोफर्स में से क्या चुनोगे ताकि तुम्हारा पूरा लुक फाइनल हो जाए?`
            : `वाह ${star}, यह तो गज़ब लगेगा! अब मेहंदी, मेकअप और फुटवेयर की बात करें—हाथों में अरेबिक या ब्राइडल मेहंदी, हल्का रोज़-न्यूड मेकअप और पैरों में गोल्डन हील्स या एम्ब्रॉयडर्ड मोजरी में से क्या पसंद करोगी?`,
        consultationCompleted: false,
        nextStylingStep: 4,
        openQueenTv: false,
      };
    }
    if (language === "mr") {
      return {
        replyText:
          gender === "men"
            ? `खूप छान ${star}! आता ग्रूमिंग आणि फुटवेअर ठरवूया—फ्रेश ग्लो, क्लासी परफ्यूम आणि पायात रॉयल मोजरी की टॅन लोफर्स आवडतील, म्हणजे लूक फायनल होईल?`
            : `वा ${star}, खूप सुंदर दिसेल! आता मेहंदी, मेकअप आणि फुटवेअरबद्दल बोलूया—हातावर अरेबिक मेहंदी, हलका रोझ-न्यूड मेकअप आणि पायात गोल्डन हील्स की मोजरी घालायची?`,
        consultationCompleted: false,
        nextStylingStep: 4,
        openQueenTv: false,
      };
    }
    if (language !== "gu") {
      return {
        replyText:
          gender === "men"
            ? `That will look super sharp ${star}! Now let's finish grooming and footwear—a fresh satin finish with woody cologne, paired with embroidered royal mojari or tan loafers to lock in your final look?`
            : `That will glow so effortlessly ${star}! Now let's plan your mehndi, makeup, and footwear—delicate Arabic henna, a soft rose-nude glam face, and champagne heels or embroidered mojari to finalize your full look?`,
        consultationCompleted: false,
        nextStylingStep: 4,
        openQueenTv: false,
      };
    }
    return {
      replyText:
        gender === "men"
          ? `વાહ ${star}, એ તો એકદમ રોયલ લાગશે! હવે ગ્રૂમિંગ અને ફૂટવેરની વાત કરીએ—ફ્રેશ ગ્લો, હળવું પરફ્યુમ અને પગમાં રોયલ મોજરી કે ટેન લોફર્સમાંથી શું પસંદ કરીશ, જેથી તારો આખો લુક ફાઈનલ થઈ જાય?`
          : `વાહ ${star}, એ તો ગજબ લાગશે! હવે મહેંદી, મેકઅપ અને ફૂટવેરની વાત કરીએ—હાથમાં અરેબિક કે બ્રાઇડલ મહેંદી, હળવો રોઝ-ન્યુડ મેકઅપ અને પગમાં ગોલ્ડન હીલ્સ કે એમ્બ્રોઇડર્ડ મોજરીમાંથી શું પસંદ કરીશ, જેથી તારો આખો લુક ફાઈનલ થઈ જાય?`,
      consultationCompleted: false,
      nextStylingStep: 4,
      openQueenTv: false,
    };
  }

  // Step 4 -> Finalize complete look
  return {
    ...buildFinalCelebrationFallback(gender, name, language),
    nextStylingStep: 5,
  };
}

function buildWarmProfileFallback(name: string, gender: "women" | "men", language: string) {
  const userName = name || "Friend";
  if (language === "hi") {
    return {
      bodyFrame: gender === "women" ? "संतुलित और ग्रेसफुल सिल्हूट" : "स्ट्रक्चर्ड और क्लासिक फ़्रेम",
      skinUndertone: "वॉर्म गोल्डन अंडरटोन",
      bestColors: [
        { name: "रोज़ गोल्ड", hex: "#E8A598" },
        { name: "शैम्पेन आइवरी", hex: "#F7E3B5" },
        { name: "वाइन मरून", hex: "#6B2438" },
        { name: "रॉयल एमराल्ड", hex: "#1F5E4B" },
      ],
      styleNote: `${userName}, आपकी हाइट और स्किन टोन पर शैम्पेन गोल्ड, रोज़-गोल्ड और गहरे रिच शेड्स बेहद खूबसूरत लगेंगे।`,
    };
  }
  if (language === "en") {
    return {
      bodyFrame: gender === "women" ? "Balanced & Graceful Silhouette" : "Tailored Classic Proportions",
      skinUndertone: "Warm Golden Undertone",
      bestColors: [
        { name: "Rose Gold", hex: "#E8A598" },
        { name: "Champagne Ivory", hex: "#F7E3B5" },
        { name: "Royal Wine", hex: "#6B2438" },
        { name: "Emerald Velvet", hex: "#1F5E4B" },
      ],
      styleNote: `${userName}, champagne gold, rose-gold embroidery, and rich jewel drapes will elevate your natural glow effortlessly.`,
    };
  }
  return {
    bodyFrame: gender === "women" ? "સંતુલિત અને ગ્રેસફુલ ફ્રેમ" : "ટેલર્ડ ક્લાસિક બિલ્ડ",
    skinUndertone: "વોર્મ ગોલ્ડન અંડરટોન",
    bestColors: [
      { name: "રોઝ ગોલ્ડ", hex: "#E8A598" },
      { name: "શેમ્પેઇન આઇવરી", hex: "#F7E3B5" },
      { name: "રોયલ વાઇન", hex: "#6B2438" },
      { name: "એમરાલ્ડ ગ્રીન", hex: "#1F5E4B" },
    ],
    styleNote: `${userName}, તમારી હાઈટ અને સ્કિન ટોન પર શેમ્પેઇન ગોલ્ડ, રોઝ-ગોલ્ડ જરી અને રિચ જ્વેલ શેડ્સ અદ્ભુત શોભશે!`,
  };
}

function buildWarmStylistFallback(
  name: string,
  gender: "women" | "men",
  occasion: string,
  category: string,
  language: string
) {
  const userName = name || (language === "hi" ? "दोस्त" : language === "gu" ? "દોસ્ત" : "Bestie");
  if (language === "hi") {
    return {
      headline: `${userName} के लिए परफेक्ट ${category} रॉयल लुक`,
      verdictBadge: "बेस्टी स्टाइल मैच ✨",
      recommendation: `${occasion} के लिए रोज़-गोल्ड, शैम्पेन आइवरी या डीप वाइन शेड में ${category} तुम्हारी हाइट और स्किन टोन पर कमाल लगेगा। वर्टिकल कढ़ाई और क्लीन फिटिंग से पूरा लुक बेहद ग्रेसफुल दिखेगा!`,
      pairingItems: [
        {
          category: gender === "women" ? "ब्लाउज़ / ड्रेप" : "कॉलर & कट",
          suggestion:
            gender === "women"
              ? "स्वीटहार्ट या हाई-नेक शैम्पेन गोल्ड एम्ब्रॉयडरी"
              : "हाई मैंडेरिन कॉलर के साथ शैम्पेन पॉकेट स्क्वेयर",
          colorHex: "#E8A598",
        },
        {
          category: gender === "women" ? "ज्वेलरी" : "वॉच & ब्रूच",
          suggestion:
            gender === "women"
              ? "कुंदन-पोलकी चोकर और नाजुक झुमके"
              : "एंटीक गोल्ड बटन और क्लासिक लेदर वॉच",
          colorHex: "#F7E3B5",
        },
        {
          category: gender === "women" ? "मेकअप टोन" : "ग्रूमिंग फिनिश",
          suggestion:
            gender === "women"
              ? "वॉर्म पीच ब्लश और रोज़-न्यूड लिप"
              : "शार्प टेपर फेड और नीट बॉक्स्ड बियर्ड",
          colorHex: "#C97F78",
        },
        {
          category: "फुटवेयर",
          suggestion:
            gender === "women"
              ? "शैम्पेन गोल्ड ब्लॉक हील्स या एम्ब्रॉयडर्ड जुत्ती"
              : "आइवरी-गोल्ड रॉयल मोजरी या टैन लोफर्स",
          colorHex: "#D4A15A",
        },
      ],
      avoidTip: "बहुत बड़े हॉरिज़ॉन्टल प्रिंट और ज़्यादा चमकते नियॉन रंगों से बचना ताकि तुम्हारा नेचुरल ग्लो निखर कर आए।",
    };
  }
  if (language === "en") {
    return {
      headline: `Curated ${category} Look for ${userName}`,
      verdictBadge: "Bestie Signature Match ✨",
      recommendation: `For ${occasion}, a tailored ${category} in warm rose-gold or champagne ivory will elongate your frame and brighten your undertone effortlessly!`,
      pairingItems: [
        { category: "Primary Drape / Cut", suggestion: `Structured ${category} with vertical zari lines`, colorHex: "#E8A598" },
        { category: "Jewelry / Accent", suggestion: "Antique Champagne Kundan or sleek metallic watch", colorHex: "#F7E3B5" },
        { category: "Beauty / Grooming", suggestion: "Warm satin glow & soft defined contour", colorHex: "#C97F78" },
        { category: "Footwear", suggestion: "Embroidered ivory block heels or royal mojari", colorHex: "#D4A15A" },
      ],
      avoidTip: "Skip overly bulky horizontal prints or stark neon shades that wash out your natural warmth.",
    };
  }
  return {
    headline: `${userName} માટે પરફેક્ટ ${category} રોયલ લુક`,
    verdictBadge: "બેસ્ટ સ્ટાઇલ મેચ ✨",
    recommendation: `${occasion} માટે રોઝ-ગોલ્ડ, શેમ્પેઇન આઇવરી કે ડીપ વાઇન શેડમાં ${category} તારી હાઈટ અને બોડી ટાઈપને એકદમ લાંબી અને રોયલ બતાવશે. હળવા વર્ટિકલ એમ્બ્રોઇડરી વર્કથી તારો લુક વધુ ગ્રેસફુલ લાગશે!`,
    pairingItems: [
      {
        category: gender === "women" ? "બ્લાઉઝ / ડ્રેપ" : "કોલર & કટ",
        suggestion:
          gender === "women"
            ? "સ્વીટહાર્ટ કે હાઈ-નેક શેમ્પેઇન ગોલ્ડ એમ્બ્રોઇડરી વર્ક"
            : "હાઈ મેન્ડેરિયન કોલર સાથે શેમ્પેઇન પોકેટ સ્ક્વેર",
        colorHex: "#E8A598",
      },
      {
        category: gender === "women" ? "જ્વેલરી" : "વોચ & બ્રૂચ",
        suggestion:
          gender === "women"
            ? "કુંદન-પોલકી ચોકર અને નાજુક ઝૂમખા"
            : "એન્ટિક ગોલ્ડ બટન્સ અને ક્લાસિક લેધર વોચ",
        colorHex: "#F7E3B5",
      },
      {
        category: gender === "women" ? "મેકઅપ ટોન" : "ગ્રૂમિંગ ફિનિશ",
        suggestion:
          gender === "women"
            ? "વોર્મ પીચ બ્લશ, સોફ્ટ બ્રાઉન આઇઝ અને રોઝ-ન્યુડ લિપ"
            : "શાર્પ ટેપર ફેડ અને નીટ બોક્સ્ડ બિયર્ડ લાઇન",
        colorHex: "#C97F78",
      },
      {
        category: "ફૂટવેર",
        suggestion:
          gender === "women"
            ? "શેમ્પેઇન ગોલ્ડ બ્લોક હીલ્સ કે એમ્બ્રોઇડર્ડ જુત્તી"
            : "આઇવરી-ગોલ્ડ રોયલ મોજરી કે ટેન લોફર્સ",
        colorHex: "#D4A15A",
      },
    ],
    avoidTip: "ખૂબ મોટા હોરિઝોન્ટલ પ્રિન્ટ કે વધુ પડતા ચમકતા નિયોન રંગો ટાળજે જેથી તારો નેચરલ ગ્લો જળવાઈ રહે.",
  };
}

const LANGUAGE_NAMES: Record<string, string> = {
  gu: "Gujarati (ગુજરાતી script)",
  hi: "Hindi (Devanagari script)",
  en: "English",
  mr: "Marathi (Devanagari script)",
  ta: "Tamil (தமிழ் script)",
  te: "Telugu (తెలుగు script)",
  bn: "Bengali (বাংলা script)",
  pa: "Punjabi (Gurmukhi script)",
  kn: "Kannada (ಕನ್ನಡ script)",
  ml: "Malayalam (മലയാളം script)",
};

async function synthesizeAoedeAudio(
  text: string,
  language: string
): Promise<CachedTtsEntry | null> {
  const cleanText = text.trim().slice(0, 1200);
  if (!cleanText) return null;

  const cacheKey = `${language}::${cleanText}`;
  const cachedAudio = serverTtsCache.get(cacheKey);
  if (cachedAudio) {
    return cachedAudio;
  }

  const ttsAi = getTtsAiClient();
  if (!ttsAi) {
    return null;
  }

  const existingPromise = inflightServerTts.get(cacheKey);
  if (existingPromise) {
    return existingPromise;
  }

  const langLabel = LANGUAGE_NAMES[language] || "Gujarati (ગુજરાતી script)";

  const synthesisPromise = (async (): Promise<CachedTtsEntry | null> => {
    const attempts: Array<{ model: string; voiceName: string; useSpeechMetadata: boolean }> = [
      { model: "gemini-3.8-flash-lite-tts", voiceName: "Aoede", useSpeechMetadata: true },
      { model: "gemini-3.8-flash-tts", voiceName: "Aoede", useSpeechMetadata: true },
      { model: "gemini-2.5-flash-preview-tts", voiceName: "Aoede", useSpeechMetadata: false },
    ];

    const now = Date.now();
    const eligible = attempts.filter((a) => now >= (modelCooldownUntil.get(a.model) || 0));
    const runOrder = eligible.length > 0 ? eligible : attempts;

    for (const attempt of runOrder) {
      try {
        const part: { text: string; speechMetadata?: { style: string } } = attempt.useSpeechMetadata
          ? {
              text: cleanText,
              speechMetadata: {
                style: `Warm, affectionate, natural Indian ${langLabel} female best friend named Shailja`,
              },
            }
          : {
              text: `Read aloud warmly in ${langLabel} (speak ONLY this exact text, nothing else): ${cleanText}`,
            };

        const response = await ttsAi.models.generateContent({
          model: attempt.model,
          contents: [
            {
              role: "user" as const,
              parts: [part],
            },
          ],
          config: {
            responseModalities: ["AUDIO"],
            speechConfig: {
              voiceConfig: {
                prebuiltVoiceConfig: { voiceName: attempt.voiceName },
              },
            },
          },
        });

        const parts = response.candidates?.[0]?.content?.parts || [];
        const audioPart = parts.find((p) => Boolean(p.inlineData?.data));
        if (audioPart?.inlineData?.data) {
          const entry: CachedTtsEntry = {
            audioBase64: audioPart.inlineData.data,
            mimeType: audioPart.inlineData.mimeType || "audio/L16;codec=pcm;rate=24000",
            voice: attempt.voiceName,
            model: attempt.model,
          };
          if (serverTtsCache.size >= 80) {
            const oldestKey = serverTtsCache.keys().next().value;
            if (oldestKey) serverTtsCache.delete(oldestKey);
          }
          serverTtsCache.set(cacheKey, entry);
          return entry;
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        const isDailyLimit = /perday|generaterequestsperday|retry in \d+h/i.test(msg);
        if (isOverloadOrTransientError(err) || isDailyLimit) {
          modelCooldownUntil.set(attempt.model, Date.now() + 45_000);
        }
        console.info(
          `TTS fallback (${attempt.model} -> next): ${isDailyLimit ? "daily quota reached" : "transient limit"}`
        );
      }
    }
    return null;
  })();

  inflightServerTts.set(cacheKey, synthesisPromise);
  try {
    return await synthesisPromise;
  } finally {
    inflightServerTts.delete(cacheKey);
  }
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: "15mb" }));

  app.get("/api/health", (_req, res) => {
    res.json({ ok: true });
  });

  app.post("/api/analyze-selfie", async (req, res) => {
    const { imageBase64, name = "Friend", gender = "women", language = "gu" } = req.body as {
      imageBase64?: string;
      name?: string;
      gender?: "women" | "men";
      language?: string;
    };

    if (!imageBase64) {
      return res.json(buildWarmProfileFallback(name, gender, language));
    }

    try {
      const ai = getAiClient();
      if (!ai) {
        return res.json(buildWarmProfileFallback(name, gender, language));
      }

      const selfiePart = toInlineImagePart(imageBase64);
      const targetLang = LANGUAGE_NAMES[language] || "Gujarati (ગુજરાતી script)";

      const prompt = `You are "My VibeBestie", an empathetic, warm, luxury Indian fashion stylist.
Analyze this user's full-length or portrait photo gently and respectfully to build their personal style profile.
User Name: ${name}
Style Track: ${gender === "men" ? "Men's Ethnic & Modern Couture" : "Women's Ethnic, Fusion & Western Couture"}
Output Language: Write all descriptive fields in ${targetLang}.

Infer:
1. "bodyFrame": A flattering, helpful silhouette/proportion observation.
2. "skinUndertone": Warm golden, warm olive, neutral peach, cool rose, or deep rich undertone.
3. "bestColors": Exactly 4 flattering Indian & modern couture shades tailored to their undertone, each with a concise localized color name and valid 6-digit hex code.
4. "styleNote": One warm, encouraging sentence addressing ${name} in ${targetLang}.`;

      const response = await generateWithFallback(
        ai,
        {
          parts: selfiePart ? [selfiePart, { text: prompt }] : [{ text: prompt }],
        },
        {
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              bodyFrame: { type: Type.STRING },
              skinUndertone: { type: Type.STRING },
              bestColors: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  properties: {
                    name: { type: Type.STRING },
                    hex: { type: Type.STRING },
                  },
                  required: ["name", "hex"],
                },
              },
              styleNote: { type: Type.STRING },
            },
            required: ["bodyFrame", "skinUndertone", "bestColors", "styleNote"],
          },
        }
      );

      const parsed = JSON.parse((response.text ?? "{}").trim());
      return res.json(parsed);
    } catch (error) {
      console.info(
        "Profile fallback activated in /api/analyze-selfie:",
        error instanceof Error ? error.message.slice(0, 120) : String(error)
      );
      return res.json(buildWarmProfileFallback(name, gender, language));
    }
  });

  app.post("/api/stylist", async (req, res) => {
    const {
      mode = "occasion",
      gender = "women",
      language = "gu",
      name = "Friend",
      profileSummary,
      occasion = "લગ્ન / સંગીત",
      outfitCategory = "Saree",
      question,
      selfieBase64,
      outfitBase64,
      selectedTrend,
    } = req.body as {
      mode?: "occasion" | "shopping-check" | "saree-matcher" | "nail-mehndi" | "hair-beard";
      gender?: "women" | "men";
      language?: string;
      name?: string;
      profileSummary?: string;
      occasion?: string;
      outfitCategory?: string;
      question?: string;
      selfieBase64?: string;
      outfitBase64?: string;
      selectedTrend?: string;
    };

    try {
      const ai = getAiClient();
      if (!ai) {
        return res.json(
          buildWarmStylistFallback(name, gender, occasion, outfitCategory, language)
        );
      }

      const targetLang = LANGUAGE_NAMES[language] || "Gujarati (ગુજરાતી script)";

      const parts: Array<{ inlineData: { mimeType: string; data: string } } | { text: string }> = [];

      const selfiePart = toInlineImagePart(selfieBase64);
      if (selfiePart) parts.push(selfiePart);
      const outfitPart = toInlineImagePart(outfitBase64);
      if (outfitPart) parts.push(outfitPart);

      const modeContext: Record<string, string> = {
        occasion:
          gender === "women"
            ? "Occasion, Height & Body Type Stylist (Saree, Dress, Indo-Western, Western)."
            : "Men's Occasion Stylist (Jodhpuri, Kurta-Pajama, Sherwani, Blazer).",
        "shopping-check":
          gender === "women"
            ? "Outfit & Shopping Fit Check ('મારા પર કેવું લાગશે? ખરીદું કે નહીં?')."
            : "Men's Outfit & Shopping Check (Shirt-Pant matching & buying advice).",
        "saree-matcher": "Saree-Blouse, Jewelry & Makeup Harmony Matcher.",
        "nail-mehndi": "Nail Art & Mehndi Trend Studio.",
        "hair-beard": "Men's Hairstyle & Beard Studio.",
      };

      const partnerHint =
        mode === "nail-mehndi" || mode === "hair-beard" || mode === "saree-matcher"
          ? "When helpful, naturally mention our Featured Local Studio Partner slot for salon, mehndi, nail art, or bridal jewellery finishing touches."
          : "";

      const systemInstruction = `You are "Shailja", ${name}'s affectionate, stylish best friend (bestie) in My VibeBestie.
STRICT LANGUAGE LOCK: Output 100% ONLY in ${targetLang}. Never mix another language.
CASUAL BEST-FRIEND TONE: Use casual buddy pronouns ("તું/તારી/તને" in Gujarati, "तुम/तुम्हारी/तुम्हें" in Hindi, warm natural bestie tone in English). NEVER use formal words like "જી", "ભાઈ", "Ji", "Bhai", "તમે", "તમારું", "आप", or "आपका".
Keep "recommendation" natural, joyful, and concise (2 to 3 crisp voice-friendly sentences) tailored specifically to ${name}'s selfie and ${gender === "men" ? "Men's" : "Women's"} track.`;

      const prompt = `Inspect ${name}'s profile (${gender === "men" ? "Men" : "Women"} track) and craft a personalized style card in ${targetLang}.
Studio Mode: ${modeContext[mode] || modeContext.occasion}
User Style Profile: ${profileSummary || "Personalized based on saved selfie"}
Occasion: ${occasion}
Outfit Category / Focus: ${outfitCategory}
Selected Trend / Color: ${selectedTrend || "Not specified"}
User Question / Note: ${question || "Give me your best personalized recommendation."}
${selfiePart ? "Image 1 is the user's saved selfie." : ""}
${outfitPart ? "The uploaded garment photo is also attached." : ""}
${partnerHint}

Return valid JSON matching the schema strictly in ${targetLang}.`;

      parts.push({ text: prompt });

      const response = await generateWithFallback(
        ai,
        { parts },
        {
          systemInstruction,
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              headline: { type: Type.STRING },
              verdictBadge: { type: Type.STRING },
              recommendation: { type: Type.STRING },
              pairingItems: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  properties: {
                    category: { type: Type.STRING },
                    suggestion: { type: Type.STRING },
                    colorHex: { type: Type.STRING },
                  },
                  required: ["category", "suggestion", "colorHex"],
                },
              },
              avoidTip: { type: Type.STRING },
            },
            required: ["headline", "verdictBadge", "recommendation", "pairingItems", "avoidTip"],
          },
        }
      );

      const parsed = JSON.parse((response.text ?? "{}").trim());
      return res.json(parsed);
    } catch (error) {
      console.info(
        "Stylist fallback activated in /api/stylist:",
        error instanceof Error ? error.message.slice(0, 120) : String(error)
      );
      return res.json(
        buildWarmStylistFallback(name, gender, occasion, outfitCategory, language)
      );
    }
  });

  function dataUrlToBlob(dataUrl: string, baseName: string): { blob: Blob; filename: string } {
    const { mimeType, data } = stripBase64Header(dataUrl);
    const ext = mimeType.includes("png") ? "png" : mimeType.includes("webp") ? "webp" : "jpg";
    const buffer = Buffer.from(data, "base64");
    return {
      blob: new Blob([buffer], { type: mimeType }),
      filename: `${baseName}.${ext}`,
    };
  }

  type GarmentCategory = "Upper-body" | "Lower-body" | "Dresses";
  type DetailedGarmentType = "Saree" | "Lehenga" | "DressOrSuit" | "Upper-body" | "Lower-body";

  async function classifyOutfitForTryOn(
    outfitBase64: string,
    gender: "women" | "men"
  ): Promise<{ category: GarmentCategory; garmentType: DetailedGarmentType; garmentDescription: string }> {
    const defaultCategory: GarmentCategory = gender === "women" ? "Dresses" : "Upper-body";
    const defaultType: DetailedGarmentType = gender === "women" ? "DressOrSuit" : "Upper-body";
    const defaultDescription =
      gender === "men"
        ? "Complete Indian men's ethnic or formal outfit shirt kurta sherwani coat"
        : "Full-body Indian traditional or modern outfit preserving exact garment silhouette";

    try {
      const ai = getAiClient();
      const outfitPart = toInlineImagePart(outfitBase64);
      if (!ai || !outfitPart) {
        return { category: defaultCategory, garmentType: defaultType, garmentDescription: defaultDescription };
      }

      const classifyPromise = ai.models.generateContent({
        model: PRIMARY_MODEL,
        contents: {
          parts: [
            outfitPart,
            {
              text: `Inspect this garment photo carefully for Virtual Try-On (${gender === "men" ? "Men's" : "Women's"} track).
Strictly identify "garmentType" as ONE of: "Saree", "Lehenga", "DressOrSuit", "Upper-body", or "Lower-body".
CRITICAL DETECTION RULES:
- Choose "Saree" if the photo shows a Saree (unstitched folded saree fabric, saree with border/pallu, draped saree on mannequin/hanger/person, Banarasi/Patola/Silk/Bandhani/Georgette saree). NEVER label a Saree as DressOrSuit!
- Choose "Lehenga" if the photo shows a Lehenga Choli / Chaniya Choli (flared skirt + blouse/choli + dupatta).
- Choose "DressOrSuit" if it is a Gown, Salwar Kameez, Anarkali, Kurti set, Western Dress, Jumpsuit, or Sherwani/Kurta set.
- Choose "Upper-body" ONLY if it is a standalone shirt, top, blouse, jacket, or blazer.
- Choose "Lower-body" ONLY if it is standalone pants, jeans, or skirt.
Also write a detailed English "garmentDescription" describing the exact garment type, colors, border design, pallu/dupatta pattern, and fabric.`,
            },
          ],
        },
        config: {
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              garmentType: { type: Type.STRING },
              garmentDescription: { type: Type.STRING },
            },
            required: ["garmentType", "garmentDescription"],
          },
        },
      });

      const response = await Promise.race([
        classifyPromise,
        new Promise<null>((resolve) => setTimeout(() => resolve(null), 5000)),
      ]);

      if (!response?.text) {
        return { category: defaultCategory, garmentDescription: defaultDescription };
      }

      const parsed = JSON.parse(response.text.trim()) as {
        garmentType?: string;
        garmentDescription?: string;
      };
      const rawType = (parsed.garmentType || "").trim();
      const garmentType: DetailedGarmentType =
        rawType === "Saree" || rawType === "Lehenga" || rawType === "DressOrSuit" || rawType === "Upper-body" || rawType === "Lower-body"
          ? rawType
          : defaultType;
      const category: GarmentCategory =
        garmentType === "Upper-body" || garmentType === "Lower-body" ? garmentType : "Dresses";
      const garmentDescription = (parsed.garmentDescription || "").trim() || defaultDescription;
      return { category, garmentType, garmentDescription };
    } catch {
      return { category: defaultCategory, garmentType: defaultType, garmentDescription: defaultDescription };
    }
  }

  async function fetchImageAsDataUrl(
    imageUrl: string,
    signal: AbortSignal
  ): Promise<string | null> {
    const imgRes = await fetch(imageUrl, { signal });
    if (!imgRes.ok) return null;
    const imgMime = imgRes.headers.get("content-type") || "image/png";
    const imgBuf = Buffer.from(await imgRes.arrayBuffer());
    return `data:${imgMime};base64,${imgBuf.toString("base64")}`;
  }

  async function readGradioSseComplete(
    sseUrl: string,
    signal: AbortSignal
  ): Promise<unknown[] | null> {
    const sseRes = await fetch(sseUrl, { signal });
    if (!sseRes.ok || !sseRes.body) return null;

    const reader = sseRes.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let currentEvent = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";

      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line) continue;
        if (line.startsWith("event:")) {
          currentEvent = line.slice(6).trim();
          if (currentEvent === "error") {
            try {
              await reader.cancel();
            } catch {
              // Ignore
            }
            return null;
          }
        } else if (line.startsWith("data:") && currentEvent === "complete") {
          const parsed = JSON.parse(line.slice(5).trim()) as unknown;
          return Array.isArray(parsed) ? parsed : null;
        }
      }
    }
    return null;
  }

  async function callFitDiTTryOn(
    selfieBase64: string,
    outfitBase64: string,
    category: GarmentCategory
  ): Promise<string | null> {
    const FITDIT_BASE = "https://boyuanjiang-fitdit.hf.space";
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 35_000);

    try {
      const human = dataUrlToBlob(selfieBase64, "human");
      const garment = dataUrlToBlob(outfitBase64, "garment");

      const form = new FormData();
      form.append("files", human.blob, human.filename);
      form.append("files", garment.blob, garment.filename);

      const uploadRes = await fetch(`${FITDIT_BASE}/gradio_api/upload`, {
        method: "POST",
        body: form,
        signal: controller.signal,
      });
      if (!uploadRes.ok) return null;

      const uploadedPaths = (await uploadRes.json()) as unknown;
      if (!Array.isArray(uploadedPaths) || uploadedPaths.length < 2) return null;

      const humanFile = {
        path: String(uploadedPaths[0]),
        meta: { _type: "gradio.FileData" },
      };
      const garmentFile = {
        path: String(uploadedPaths[1]),
        meta: { _type: "gradio.FileData" },
      };

      // For Lehenga Choli / Saree / Gown / Full Dress, extend bottom & side mask so NO old pants/jeans stay visible
      const isFullBody = category === "Dresses";
      const maskCallRes = await fetch(`${FITDIT_BASE}/gradio_api/call/generate_mask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          data: [
            humanFile,
            category,
            0,
            isFullBody ? 24 : 0,
            isFullBody ? 12 : 0,
            isFullBody ? 12 : 0,
          ],
        }),
        signal: controller.signal,
      });
      if (!maskCallRes.ok) return null;

      const maskCallData = (await maskCallRes.json()) as { event_id?: string };
      if (!maskCallData?.event_id) return null;

      const maskOutputs = await readGradioSseComplete(
        `${FITDIT_BASE}/gradio_api/call/generate_mask/${maskCallData.event_id}`,
        controller.signal
      );
      if (!maskOutputs || maskOutputs.length < 2) return null;

      const procCallRes = await fetch(`${FITDIT_BASE}/gradio_api/call/process`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          data: [
            humanFile,
            garmentFile,
            maskOutputs[0],
            maskOutputs[1],
            20,
            2,
            -1,
            1,
            "768x1024",
          ],
        }),
        signal: controller.signal,
      });
      if (!procCallRes.ok) return null;

      const procCallData = (await procCallRes.json()) as { event_id?: string };
      if (!procCallData?.event_id) return null;

      const procOutputs = await readGradioSseComplete(
        `${FITDIT_BASE}/gradio_api/call/process/${procCallData.event_id}`,
        controller.signal
      );
      const gallery = Array.isArray(procOutputs?.[0]) ? procOutputs[0] : null;
      const firstItem = gallery?.[0] as { image?: { url?: string; path?: string } } | undefined;
      const resultUrl =
        firstItem?.image?.url ||
        (firstItem?.image?.path
          ? `${FITDIT_BASE}/gradio_api/file=${firstItem.image.path}`
          : null);
      if (!resultUrl) return null;

      return await fetchImageAsDataUrl(resultUrl, controller.signal);
    } catch (err) {
      console.info(
        "boyuanjiang/FitDiT unavailable or timed out:",
        err instanceof Error ? err.message.slice(0, 120) : String(err)
      );
      return null;
    } finally {
      clearTimeout(timeoutId);
    }
  }

  async function callOotDiffusionTryOn(
    selfieBase64: string,
    outfitBase64: string,
    category: GarmentCategory
  ): Promise<string | null> {
    const OOTD_BASE = "https://levihsu-ootdiffusion.hf.space";
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 22_000);

    try {
      const human = dataUrlToBlob(selfieBase64, "human");
      const garment = dataUrlToBlob(outfitBase64, "garment");

      const form = new FormData();
      form.append("files", human.blob, human.filename);
      form.append("files", garment.blob, garment.filename);

      const uploadRes = await fetch(`${OOTD_BASE}/gradio_api/upload`, {
        method: "POST",
        body: form,
        signal: controller.signal,
      });
      if (!uploadRes.ok) return null;

      const uploadedPaths = (await uploadRes.json()) as unknown;
      if (!Array.isArray(uploadedPaths) || uploadedPaths.length < 2) return null;

      const ootdCategory = category === "Dresses" ? "Dress" : category;
      const callRes = await fetch(`${OOTD_BASE}/gradio_api/call/process_dc`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          data: [
            { path: String(uploadedPaths[0]), meta: { _type: "gradio.FileData" } },
            { path: String(uploadedPaths[1]), meta: { _type: "gradio.FileData" } },
            ootdCategory,
            1,
            20,
            2,
            -1,
          ],
        }),
        signal: controller.signal,
      });
      if (!callRes.ok) return null;

      const callData = (await callRes.json()) as { event_id?: string };
      if (!callData?.event_id) return null;

      const outputs = await readGradioSseComplete(
        `${OOTD_BASE}/gradio_api/call/process_dc/${callData.event_id}`,
        controller.signal
      );
      const gallery = Array.isArray(outputs?.[0]) ? outputs[0] : null;
      const firstItem = gallery?.[0] as { image?: { url?: string; path?: string } } | undefined;
      const resultUrl =
        firstItem?.image?.url ||
        (firstItem?.image?.path
          ? `${OOTD_BASE}/gradio_api/file=${firstItem.image.path}`
          : null);
      if (!resultUrl) return null;

      return await fetchImageAsDataUrl(resultUrl, controller.signal);
    } catch {
      return null;
    } finally {
      clearTimeout(timeoutId);
    }
  }

  async function callIdmVtonTryOn(
    selfieBase64: string,
    outfitBase64: string,
    gender: "women" | "men",
    customGarmentDescription?: string
  ): Promise<string | null> {
    const IDM_VTON_BASE = "https://yisol-idm-vton.hf.space";
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 24_000);

    try {
      const human = dataUrlToBlob(selfieBase64, "human");
      const garment = dataUrlToBlob(outfitBase64, "garment");

      const form = new FormData();
      form.append("files", human.blob, human.filename);
      form.append("files", garment.blob, garment.filename);

      const uploadRes = await fetch(`${IDM_VTON_BASE}/upload`, {
        method: "POST",
        body: form,
        signal: controller.signal,
      });
      if (!uploadRes.ok) {
        return null;
      }

      const uploadedPaths = (await uploadRes.json()) as unknown;
      if (!Array.isArray(uploadedPaths) || uploadedPaths.length < 2) {
        return null;
      }

      const garmentDescription =
        customGarmentDescription ||
        (gender === "men"
          ? "Full-body Indian men's ethnic or formal outfit shirt kurta sherwani blazer completely replacing upper and lower wear"
          : "Full-body Indian women's lehenga choli saree gown or dress from top blouse all the way down to the floor-length skirt, completely replacing original pants and jeans while keeping real face and pose");

      const callRes = await fetch(`${IDM_VTON_BASE}/call/tryon`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          data: [
            {
              background: {
                path: String(uploadedPaths[0]),
                meta: { _type: "gradio.FileData" },
              },
              layers: [],
              composite: null,
            },
            {
              path: String(uploadedPaths[1]),
              meta: { _type: "gradio.FileData" },
            },
            garmentDescription,
            true,
            false,
            30,
            42,
          ],
        }),
        signal: controller.signal,
      });

      if (!callRes.ok) {
        return null;
      }

      const callData = (await callRes.json()) as { event_id?: string };
      if (!callData?.event_id) {
        return null;
      }

      const outputs = await readGradioSseComplete(
        `${IDM_VTON_BASE}/call/tryon/${callData.event_id}`,
        controller.signal
      );
      const firstOutput = (outputs?.[0] as { url?: string; path?: string } | undefined) || null;
      const resultUrl =
        firstOutput?.url ||
        (firstOutput?.path ? `${IDM_VTON_BASE}/file=${firstOutput.path}` : null);
      if (!resultUrl) return null;

      return await fetchImageAsDataUrl(resultUrl, controller.signal);
    } catch (err) {
      console.info(
        "yisol/IDM-VTON queue busy or unavailable:",
        err instanceof Error ? err.message.slice(0, 120) : String(err)
      );
      return null;
    } finally {
      clearTimeout(timeoutId);
    }
  }

  async function callGeminiHdFullBodyTryOn(
    selfieBase64: string,
    outfitBase64: string,
    gender: "women" | "men",
    garmentType: DetailedGarmentType,
    garmentDescription: string
  ): Promise<string | null> {
    try {
      const ai = getAiClient();
      const selfiePart = toInlineImagePart(selfieBase64);
      const outfitPart = toInlineImagePart(outfitBase64);
      if (!ai || !selfiePart || !outfitPart) return null;

      const trackLabel = gender === "men" ? "Indian man" : "Indian woman";
      const hdPrompt = `ULTRA-REALISTIC FULL-BODY HD VIRTUAL TRY-ON PHOTOGRAPHY:
Image 1 is the real person (${trackLabel}). Image 2 is the exact garment/outfit to wear.
Task: Dress the exact person from Image 1 in the COMPLETE full-body outfit from Image 2 (${garmentDescription}).
STRICT RULES:
1. STRICT GARMENT SILHOUETTE & DRAPE FIDELITY (${garmentType}):
${garmentType === "Saree"
  ? "- THIS IS AN INDIAN SAREE! You MUST drape Image 2 as an authentic, traditional Indian Saree with neat front waist pleats, a matching fitted blouse, and the decorated Pallu (border end) draped gracefully over the left shoulder! NEVER turn a Saree into a Western dress, gown, frock, or salwar suit!"
  : garmentType === "Lehenga"
  ? "- THIS IS A LEHENGA CHOLI (CHANIYA CHOLI)! Dress the person in a fitted choli blouse, a voluminous flared lehenga skirt from waist to floor, and a matching dupatta. Do NOT turn it into a straight dress."
  : "- Preserve the exact cut, neckline, sleeves, and full-length silhouette of the outfit in Image 2."}
- Show a complete full-length portrait from head to toe, completely replacing all original clothes from Image 1.
2. EXACT IDENTITY PRESERVATION: Keep the person’s exact real face, facial features, skin tone, hair, expression, and natural body proportions from Image 1 100% unchanged.
3. EXACT GARMENT FIDELITY: Match the exact colors, embroidery, zari work, print, fabric texture, and border patterns of Image 2 with crisp 4K studio clarity.
4. NATURAL STUDIO LIGHTING: Clean, high-definition editorial portrait lighting with realistic fabric folds, natural shadows, and sharp focus.`;

      const imageModels = ["gemini-2.5-flash-image", "gemini-3-pro-image-preview"];
      for (const imgModel of imageModels) {
        try {
          const response = await ai.models.generateContent({
            model: imgModel,
            contents: {
              parts: [selfiePart, outfitPart, { text: hdPrompt }],
            },
            config: {
              responseModalities: ["IMAGE"],
            },
          });
          const parts = response.candidates?.[0]?.content?.parts || [];
          const imgPart = parts.find((p) => Boolean(p.inlineData?.data));
          if (imgPart?.inlineData?.data) {
            const mime = imgPart.inlineData.mimeType || "image/png";
            return `data:${mime};base64,${imgPart.inlineData.data}`;
          }
        } catch (modelErr) {
          console.info(`HD Try-On model ${imgModel} skipped:`, modelErr instanceof Error ? modelErr.message.slice(0, 100) : String(modelErr));
        }
      }
      return null;
    } catch {
      return null;
    }
  }

  async function callFullBodyVirtualTryOn(
    selfieBase64: string,
    outfitBase64: string,
    gender: "women" | "men"
  ): Promise<string | null> {
    const { category, garmentType, garmentDescription } = await classifyOutfitForTryOn(outfitBase64, gender);

    const geminiHdResult = await callGeminiHdFullBodyTryOn(
      selfieBase64,
      outfitBase64,
      gender,
      garmentType,
      garmentDescription
    );
    if (geminiHdResult) {
      return geminiHdResult;
    }

    // Primary: FitDiT supports full-body "Dresses" (blouse/top down to floor-length lehenga/saree/gown) removing old pants/jeans
    const fitditResult = await callFitDiTTryOn(selfieBase64, outfitBase64, category);
    if (fitditResult) {
      return fitditResult;
    }

    // Secondary fallback for full-body Dresses: OOTDiffusion Dress-Code
    if (category === "Dresses") {
      const ootdResult = await callOotDiffusionTryOn(selfieBase64, outfitBase64, category);
      if (ootdResult) {
        return ootdResult;
      }
    }

    // Final fallback: IDM-VTON with full-body garment description
    return await callIdmVtonTryOn(selfieBase64, outfitBase64, gender, garmentDescription);
  }

  function getTryOnStep1Question(language: string): string {
    if (language === "gu") {
      return "આ પૂરો લુક તું ધ્યાનથી જોઈ લે, તને કેવો લાગે છે? આ રંગ અને ડિઝાઇન તારા પર ખરેખર ખીલે છે—જો તને આ લુક ગમ્યો હોય તો આપણે આગળ તૈયાર થવાનું શરૂ કરીએ, અથવા બીજો ડ્રેસ ટ્રાય કરવો છે?";
    }
    if (language === "hi") {
      return "यह पूरा लुक ध्यान से देख ले, तुझे कैसा लग रहा है? यह रंग और डिज़ाइन तुझ पर सच में खिल रहा है—अगर तुझे यह लुक पसंद आया हो तो हम आगे तैयार होना शुरू करें, या कोई दूसरी ड्रेस ट्राई करनी है?";
    }
    if (language === "mr") {
      return "हा पूर्ण लूक नीट बघ, तुला कसा वाटतोय? हा रंग आणि डिझाइन तुझ्यावर खरंच खूप खुलतंय—जर तुला हा लूक आवडला असेल तर आपण पुढे तयार व्हायला सुरुवात करूया का, की दुसरा ड्रेस ट्राय करायचा आहे?";
    }
    return "Take a close look at this full outfit—how do you feel in it? This color and design really shine on you! If you love this look, shall we start getting you ready step by step, or would you like to try another dress?";
  }

  function buildDynamicReviewFallback(
    name: string,
    language: string,
    occasion: string
  ): string {
    const occNote = occasion.trim() ? ` (${occasion.trim()})` : "";
    const step1Q = getTryOnStep1Question(language);
    if (language === "hi") {
      return `वाह ${name}, यह पूरा आउटफिट${occNote} तुम्हारे ऊपर बेहद ग्रेसफुल लग रहा है! ${step1Q}`;
    }
    if (language === "gu") {
      return `વાહ ${name}, તારા પર આ પૂરો ડ્રેસ${occNote} એકદમ અદ્ભુત લાગે છે! ${step1Q}`;
    }
    if (language === "mr") {
      return `वा ${name}, तुझ्यावर हा पूर्ण ड्रेस${occNote} खूप सुंदर दिसतोय! ${step1Q}`;
    }
    return `Ooh ${name}, this full outfit${occNote} looks stunning on you! ${step1Q}`;
  }

  app.post("/api/virtual-tryon-review", async (req, res) => {
    const {
      selfieBase64,
      outfitBase64,
      gender = "women",
      language = "gu",
      name = "Friend",
      occasion = "",
    } = req.body as {
      selfieBase64?: string;
      outfitBase64?: string;
      gender?: "women" | "men";
      language?: string;
      name?: string;
      occasion?: string;
    };

    const targetLang = LANGUAGE_NAMES[language] || "Gujarati (ગુજરાતી script)";
    const step1Question = getTryOnStep1Question(language);
    let reviewText = "";

    try {
      const ai = getAiClient();
      if (ai && outfitBase64) {
        const parts: Array<{ inlineData: { mimeType: string; data: string } } | { text: string }> =
          [];
        const selfiePart = toInlineImagePart(selfieBase64);
        if (selfiePart) parts.push(selfiePart);
        const outfitPart = toInlineImagePart(outfitBase64);
        if (outfitPart) parts.push(outfitPart);

        const reviewPrompt = `You are "Shailja", ${name}'s affectionate, stylish best friend.
STRICT LANGUAGE LOCK: Output 100% ONLY in ${targetLang}. Never switch languages.
CASUAL BEST-FRIEND TONE: Address ${name} warmly using casual "તું/તારી/તને" in Gujarati, "तुम/तुम्हारी/तुम्हें" in Hindi, or warm buddy English. NEVER use "જી", "ભાઈ", "તમે", "તમારું", "आप", or "आपका".
${selfiePart ? "Image 1 is the user's saved selfie." : ""} ${outfitPart ? "The garment photo is attached." : ""}
Track: ${gender === "men" ? "Men's fashion" : "Women's fashion"}.
Occasion context: ${occasion.trim() || "Festive / Party / Personal styling"}.

STEP 1 OF STYLING (FULL LOOK OPINION ONLY):
Write ONLY 1 short, excited sentence praising the full outfit's actual color/embroidery/pattern on ${name}.
STRICT RULE: Do NOT mention hairstyles, jewelry, earrings, makeup, footwear, or Queen TV yet—we will discuss those step by step AFTER the user likes the full outfit.
Do NOT ask a closing question (the exact Step 1 question will be appended automatically). Output plain text only—no quotes, no emojis, no bullet points.`;

        parts.push({ text: reviewPrompt });

        const response = await generateAshkaWithFallback(
          ai,
          { parts },
          { thinkingConfig: { thinkingLevel: ThinkingLevel.LOW } }
        );
        const coreReaction = (response.text ?? "").trim();
        if (coreReaction) {
          reviewText = `${coreReaction} ${step1Question}`;
        }
      }
    } catch (error) {
      console.info(
        "Dynamic review fallback in /api/virtual-tryon-review:",
        error instanceof Error ? error.message.slice(0, 120) : String(error)
      );
    }

    if (!reviewText) {
      reviewText = buildDynamicReviewFallback(name, language, occasion);
    }

    const audio = await synthesizeAoedeAudio(reviewText, language);
    return res.json({
      reviewText,
      audioBase64: audio?.audioBase64 ?? null,
      mimeType: audio?.mimeType ?? null,
    });
  });

  app.post("/api/virtual-tryon", async (req, res) => {
    const {
      selfieBase64,
      outfitBase64,
      gender = "women",
      language = "gu",
      name = "Friend",
      imageOnly = false,
    } = req.body as {
      selfieBase64?: string;
      outfitBase64?: string;
      gender?: "women" | "men";
      language?: string;
      name?: string;
      imageOnly?: boolean;
    };

    if (!outfitBase64) {
      return res.json({
        tryOnImageUrl: null,
        reviewCompliment: imageOnly ? undefined : buildDynamicReviewFallback(name, language, ""),
        vtonBusy: true,
      });
    }

    const vtonPromise = selfieBase64
      ? callFullBodyVirtualTryOn(selfieBase64, outfitBase64, gender)
      : Promise.resolve(null);

    if (imageOnly) {
      const tryOnImageUrl = await vtonPromise;
      return res.json({
        tryOnImageUrl,
        vtonBusy: !tryOnImageUrl,
      });
    }

    const targetLang = LANGUAGE_NAMES[language] || "Gujarati (ગુજરાતી script)";

    const visionReviewPromise = (async () => {
      try {
        const ai = getAiClient();
        if (!ai) return buildDynamicReviewFallback(name, language, "");

        const parts: Array<{ inlineData: { mimeType: string; data: string } } | { text: string }> =
          [];
        const selfiePart = toInlineImagePart(selfieBase64);
        if (selfiePart) parts.push(selfiePart);
        const outfitPart = toInlineImagePart(outfitBase64);
        if (outfitPart) parts.push(outfitPart);

        const visionPrompt = `You are "Shailja", ${name}'s affectionate, excited fashion best friend.
STRICT LANGUAGE LOCK: Output ONLY in ${targetLang}.
CASUAL BEST-FRIEND TONE: Address ${name} warmly using casual "તું/તારી" in Gujarati, "तुम/तुम्हारी" in Hindi, or casual bestie English. NEVER use "જી", "ભાઈ", "તમે", "તમારું", or "आप".
Look at ${selfiePart ? "the person's face/skin tone in Image 1 and the outfit in Image 2" : "the outfit photo"} (${gender === "men" ? "Men's track" : "Women's track"}).
Write 1 short sentence praising the actual full outfit on ${name}, then ask whether they love this full look so we can start getting ready step by step, or try another dress.`;

        parts.push({ text: visionPrompt });

        const response = await generateAshkaWithFallback(
          ai,
          { parts },
          { thinkingConfig: { thinkingLevel: ThinkingLevel.LOW } }
        );
        return (response.text ?? "").trim() || buildDynamicReviewFallback(name, language, "");
      } catch {
        return buildDynamicReviewFallback(name, language, "");
      }
    })();

    const [reviewCompliment, tryOnImageUrl] = await Promise.all([
      visionReviewPromise,
      vtonPromise,
    ]);

    return res.json({
      tryOnImageUrl,
      reviewCompliment,
      vtonBusy: !tryOnImageUrl,
    });
  });

  app.post("/api/ashka-chat", async (req, res) => {
    const {
      message = "",
      outfitBase64,
      selfieBase64,
      gender = "women",
      language = "gu",
      name = "Friend",
      hasTryOn = false,
      stylingStep = 1,
      previousChoices = [],
    } = req.body as {
      message?: string;
      outfitBase64?: string;
      selfieBase64?: string;
      gender?: "women" | "men";
      language?: string;
      name?: string;
      queenTvOffered?: boolean;
      hasTryOn?: boolean;
      stylingStep?: number;
      previousChoices?: string[];
    };

    if (message.trim() && isExplicitQueenTvRequest(message)) {
      const openingReply =
        language === "hi"
          ? "वाह! चलो तुम्हारा Queen TV Gold Premium फैशन रनवे वीडियो सैंपल दिखाती हूँ!"
          : language === "gu"
          ? "વાહ! ચાલ તારો Queen TV Gold Premium ફેશન રનવે વિડીયો સેમ્પલ બતાવું!"
          : language === "mr"
          ? "वा! चल तुझा Queen TV Gold Premium फॅशन रनवे व्हिडिओ सॅम्पल दाखवते!"
          : "Yay! Let me show you your Queen TV Gold Premium fashion runway video sample!";
      return res.json({
        replyText: openingReply,
        consultationCompleted: true,
        openQueenTv: true,
      });
    }

    if (hasTryOn && isTryAnotherOutfit(message)) {
      const nextClothesReply =
        language === "hi"
          ? `बिल्कुल ${name}! चलो दूसरा आउटफिट ट्राई करते हैं—नीचे 'कपड़ों की फोटो अपलोड करें' से नए कपड़े दिखाओ!`
          : language === "gu"
          ? `ચોક્કસ ${name}! ચાલ હજી બીજા કપડાં ટ્રાય કરીએ—નીચે 'કપડાનો ફોટો અપલોડ કરો' થી નવા કપડાં બતાવ!`
          : `Of course ${name}! Let's try another outfit—use 'Upload Outfit Photo' below to pick your next look!`;
      return res.json({
        replyText: nextClothesReply,
        consultationCompleted: false,
        tryAnotherOutfit: true,
        nextStylingStep: 0,
        openQueenTv: false,
      });
    }

    const isPostTryOnMode = Boolean(hasTryOn || outfitBase64);
    const activeStep = isPostTryOnMode ? Math.max(1, Number(stylingStep) || 1) : 0;
    const isFinalStep = isPostTryOnMode && activeStep >= 4;
    const isFinalLook = (!isPostTryOnMode && isFinalLookApproval(message)) || isFinalStep;
    const nextStylingStep = isPostTryOnMode ? Math.min(5, activeStep + 1) : 0;

    try {
      const ai = getAiClient();
      if (!ai) {
        if (!isPostTryOnMode && isFinalLook) {
          return res.json(buildFinalCelebrationFallback(gender, name, language));
        }
        return res.json(
          buildStepByStepChatFallback(
            activeStep,
            message,
            isPostTryOnMode,
            gender,
            name,
            language
          )
        );
      }

      const targetLang = LANGUAGE_NAMES[language] || "Gujarati (ગુજરાતી script)";
      const parts: Array<{ inlineData: { mimeType: string; data: string } } | { text: string }> = [];

      const selfiePart = toInlineImagePart(selfieBase64);
      if (selfiePart) parts.push(selfiePart);
      const outfitPart = toInlineImagePart(outfitBase64);
      if (outfitPart) parts.push(outfitPart);

      const priorContext =
        Array.isArray(previousChoices) && previousChoices.length > 0
          ? `User's previous decisions in this styling session: ${previousChoices.join(" | ")}`
          : "No prior accessory choices made yet.";

      let stepPrompt = "";
      if (isPostTryOnMode) {
        if (activeStep <= 1) {
          stepPrompt = `STEP 2 — HAIRSTYLE DISCUSSION ONLY:
- The user liked their full outfit look ("${message || "ગમ્યો, આગળ વધીએ"}") and wants to start getting ready step by step!
- STRICT RULE: Discuss ONLY HAIRSTYLE right now. Do NOT jump ahead to jewelry, mehndi, makeup, footwear, or Queen TV!
- Notice the exact outfit in the attached photo (e.g. ચણિયાચોળી / સાડી / ગાઉન / ડ્રેસ / શેરવાની) and ${name}'s face shape in their selfie.
- Ask warmly in ${targetLang} about their hairstyle choice—for example in Gujarati for Women: "હવે આ ચણિયાચોળી/ડ્રેસ પર હેરસ્ટાઇલ કેવી કરવી છે? વાળ ખુલ્લા સોફ્ટ કર્લ્સ રાખવા છે કે પછી ગજરા સાથે હળવો અંબોડો (Bun) સારો લાગશે? તને શું વધારે ગમે છે?" (${gender === "men" ? "For Men: ask between a sharp clean side-part with defined beard vs textured volume hair." : "Offer open soft curls vs low bun with gajra tailored to this outfit!"}).`;
        } else if (activeStep === 2) {
          stepPrompt = `STEP 3 — JEWELRY / ACCESSORIES DISCUSSION ONLY:
- The user just shared their hairstyle preference: "${message}"
- ${priorContext}
- STRICT RULE: Discuss ONLY JEWELRY (or Men's watch/brooch) right now. Do NOT discuss mehndi, makeup, footwear, or Queen TV yet!
- First react warmly to their chosen hairstyle ("${message}"), then ask in ${targetLang} what jewelry vibe they want—for example in Gujarati for Women: "સરસ! હવે આના પર જ્વેલરી કેવી રાખવી છે—હેવી ચોકર સેટ અને ઝુમકા પહેરવા છે કે પછી સિમ્પલ અને એલિગન્ટ રાખવું છે?" (${gender === "men" ? "For Men: ask between a royal brooch & statement gold watch vs minimal sleek accessories." : "Offer heavy choker & jhumkas vs simple & elegant."}).`;
        } else if (activeStep === 3) {
          stepPrompt = `STEP 4 — MEHNDI, MAKEUP & FOOTWEAR DISCUSSION:
- The user just shared their jewelry/accessory preference: "${message}"
- ${priorContext}
- STRICT RULE: Acknowledge their jewelry choice warmly, and NOW warmly discuss Mehndi, Makeup (or Grooming for Men), & Footwear tailored to their outfit colors and occasion, asking what they prefer so you can finalize the full look together! Never mention Queen TV.`;
        } else {
          stepPrompt = `STEP 5 — FINALIZE COMPLETE PERSONALIZED LOOK:
- ${priorContext}
- User's final styling choice: "${message}"
- Warmly celebrate ${name}'s complete customized look (briefly weaving together their outfit + hairstyle + jewelry + mehndi/makeup/footwear choices!) with a heartfelt 2-line poetic Shayari in ${targetLang}, and ask if they want to download the photo or try another outfit. Never mention Queen TV.`;
        }
      } else if (isFinalLook) {
        stepPrompt = `FINAL LOOK CELEBRATION MODE ACTIVE:
- Begin immediately with a heartfelt 2-line poetic Shayari praising ${name}'s final look in ${targetLang}, plus 1 finishing styling tip. Never mention Queen TV or video.`;
      } else {
        stepPrompt = `- Give tailored fashion styling advice based on ${name}'s saved selfie, gender (${gender}), and question, and warmly invite them to upload an outfit photo below to try it on. Never mention Queen TV or any video.`;
      }

      const systemInstruction = `You are "Shailja", the user's warm, affectionate, upbeat best friend (bestie) in My VibeBestie having an intimate step-by-step getting-ready chat.
STRICT LANGUAGE LOCK: You MUST reply 100% ONLY in ${targetLang}. Never mix another language.
CASUAL BEST-FRIEND TONE:
- Talk strictly like a close, loving best friend (casual "તું/તારી/તને" in Gujarati, casual "तुम/तुम्हारी/तुम्हें" in Hindi, warm natural buddy tone in English).
- Address ${name} naturally whenever it feels warm.
- FORBIDDEN WORDS: NEVER use "જી", "ભાઈ", "Ji", "Bhai", "તમે", "તમારું", "आप", or "आपका".
- STRICT PROHIBITION: NEVER mention "Queen TV", "runway video", "video sample", or any video at all. Always set consultationCompleted=false and openQueenTv=false.
- Keep replyText crisp, intimate, and voice-friendly: strictly 2 to 3 short warm sentences ending with a single friendly question so the conversation continues naturally step by step.
${stepPrompt}`;

      const prompt = `User Name: ${name}
Track: ${gender === "men" ? "Men's Ethnic & Modern Grooming" : "Women's Ethnic, Bridal & Festive Couture"}
Required Output Language: ${targetLang}
Current Styling Step: ${activeStep}
${priorContext}
User Message: ${message || "Let's continue getting ready!"}
${selfiePart ? "Image 1 is the user's saved selfie." : ""}
${outfitPart ? "The outfit photo is attached." : ""}

Respond ONLY in ${targetLang} as JSON with { replyText, consultationCompleted: false, openQueenTv: false }.`;

      parts.push({ text: prompt });

      const response = await generateAshkaWithFallback(
        ai,
        { parts },
        {
          systemInstruction,
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              replyText: { type: Type.STRING },
              consultationCompleted: { type: Type.BOOLEAN },
              openQueenTv: { type: Type.BOOLEAN },
            },
            required: ["replyText", "consultationCompleted", "openQueenTv"],
          },
        }
      );

      const parsed = JSON.parse((response.text ?? "{}").trim()) as {
        replyText?: string;
        consultationCompleted?: boolean;
        openQueenTv?: boolean;
      };

      let replyText = (parsed.replyText || "").trim();
      if (!replyText) {
        const fb = buildStepByStepChatFallback(
          activeStep,
          message,
          isPostTryOnMode,
          gender,
          name,
          language
        );
        replyText = fb.replyText;
      }

      return res.json({
        replyText,
        consultationCompleted: false,
        isFinalCelebration: isFinalLook,
        nextStylingStep,
        openQueenTv: false,
      });
    } catch (error) {
      console.info(
        "Ashka chat fallback activated in /api/ashka-chat:",
        error instanceof Error ? error.message.slice(0, 120) : String(error)
      );
      if (!isPostTryOnMode && isFinalLook) {
        return res.json(buildFinalCelebrationFallback(gender, name, language));
      }
      return res.json(
        buildStepByStepChatFallback(
          activeStep,
          message,
          isPostTryOnMode,
          gender,
          name,
          language
        )
      );
    }
  });

  app.post("/api/tts", async (req, res) => {
    const { text = "", language = "gu" } = req.body as {
      text?: string;
      language?: string;
    };

    const cleanText = text.trim().slice(0, 1200);
    if (!cleanText) {
      return res.status(400).json({ error: "Text is required for TTS" });
    }

    const result = await synthesizeAoedeAudio(cleanText, language);
    if (result) {
      return res.json(result);
    }
    return res.status(503).json({ audioBase64: null, error: "Aoede audio temporarily unavailable" });
  });

  const distPath = path.resolve(__dirname, "dist");
  const isDevMode =
    process.env.NODE_ENV !== "production" &&
    (process.env.npm_lifecycle_event === "dev" ||
      process.execArgv.some((arg) => arg.includes("tsx")) ||
      process.argv.some((arg) => arg.includes("tsx")));

  if (isDevMode) {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    if (fs.existsSync(distPath)) {
      app.use(express.static(distPath));
    }
    app.get("*", (_req, res) => {
      const indexFile = path.join(distPath, "index.html");
      if (fs.existsSync(indexFile)) {
        return res.sendFile(indexFile);
      }
      return res.status(200).send("My VibeBestie API server is running.");
    });
  }

  const hasReverseProxy = Boolean(
    process.env.NGINX_PORT || process.env.CONTROL_PLANE_API_DIR
  );
  const preferredPort = isDevMode
    ? 3000
    : hasReverseProxy
    ? Number(process.env.DEFAULT_APP_PORT) || 3000
    : Number(process.env.PORT) || 3000;

  await new Promise<void>((resolve, reject) => {
    const server = app.listen(preferredPort, "0.0.0.0", () => {
      console.log(`My VibeBestie server running on http://0.0.0.0:${preferredPort}`);
      resolve();
    });

    server.on("error", (err: NodeJS.ErrnoException) => {
      if (err.code === "EADDRINUSE" && preferredPort !== 3000) {
        console.info(
          `Port ${preferredPort} already in use; falling back to port 3000...`
        );
        const fallbackServer = app.listen(3000, "0.0.0.0", () => {
          console.log("My VibeBestie server running on http://0.0.0.0:3000");
          resolve();
        });
        fallbackServer.on("error", reject);
      } else {
        reject(err);
      }
    });
  });
}

startServer().catch((err) => {
  console.error("Fatal server startup error:", err);
  process.exit(1);
});
