import { createContext, useContext, useEffect, useMemo, useState } from 'react';
import type { ChatMessage, Demand, Lang, Quote } from './types';
import { loadDemands, saveDemands, uid } from './lib/storage';
import { seedDemands } from './seed';

interface AppState {
  lang: Lang;
  setLang: (l: Lang) => void;
  city: string;
  setCity: (c: string) => void;
  demands: Demand[];
  addDemand: (d: Omit<Demand, 'id' | 'createdAt' | 'quotes'>) => Demand;
  addQuote: (demandId: string, q: Omit<Quote, 'id' | 'createdAt' | 'messages' | 'exchanged'>) => void;
  addMessage: (demandId: string, quoteId: string, msg: Omit<ChatMessage, 'id' | 'createdAt'>) => void;
  markExchanged: (demandId: string, quoteId: string) => void;
}

const AppContext = createContext<AppState | null>(null);

export function AppProvider({ children }: { children: React.ReactNode }) {
  const [lang, setLang] = useState<Lang>('gu');
  const [city, setCity] = useState('All India');
  const [demands, setDemands] = useState<Demand[]>(() => loadDemands() ?? seedDemands());

  useEffect(() => {
    saveDemands(demands);
  }, [demands]);

  const value = useMemo<AppState>(
    () => ({
      lang,
      setLang,
      city,
      setCity,
      demands,
      addDemand: (d) => {
        const demand: Demand = { ...d, id: uid(), createdAt: Date.now(), quotes: [] };
        setDemands((prev) => [demand, ...prev]);
        return demand;
      },
      addQuote: (demandId, q) => {
        setDemands((prev) =>
          prev.map((d) =>
            d.id === demandId
              ? { ...d, quotes: [...d.quotes, { ...q, id: uid(), createdAt: Date.now(), messages: [], exchanged: false }] }
              : d,
          ),
        );
      },
      addMessage: (demandId, quoteId, msg) => {
        setDemands((prev) =>
          prev.map((d) =>
            d.id === demandId
              ? {
                  ...d,
                  quotes: d.quotes.map((q) =>
                    q.id === quoteId
                      ? { ...q, messages: [...q.messages, { ...msg, id: uid(), createdAt: Date.now() }] }
                      : q,
                  ),
                }
              : d,
          ),
        );
      },
      markExchanged: (demandId, quoteId) => {
        setDemands((prev) =>
          prev.map((d) =>
            d.id === demandId
              ? { ...d, quotes: d.quotes.map((q) => (q.id === quoteId ? { ...q, exchanged: true } : q)) }
              : d,
          ),
        );
      },
    }),
    [lang, city, demands],
  );

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}

export function useApp(): AppState {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error('useApp must be used within AppProvider');
  return ctx;
}
