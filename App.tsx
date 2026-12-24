import { useMemo, useState } from 'react';
import { Flame, Search } from 'lucide-react';
import type { Demand, FeedFilter } from './types';
import { t } from './i18n';
import { useApp } from './state';
import Header from './components/Header';
import Footer from './components/Footer';
import DemandCard from './components/DemandCard';
import PostDemandModal from './components/PostDemandModal';
import QuoteModal from './components/QuoteModal';
import ChatModal from './components/ChatModal';
import ShareDemandModal from './components/ShareDemandModal';
import { SafetyBanner } from './components/Safety';

type ModalState =
  | { kind: 'none' }
  | { kind: 'postDemand' }
  | { kind: 'quote'; demandId: string }
  | { kind: 'chat'; demandId: string; quoteId: string }
  | { kind: 'share'; demandId: string };

export default function App() {
  const { lang, city, demands, addDemand, addQuote, addMessage, markExchanged } = useApp();
  const [filter, setFilter] = useState<FeedFilter>('all');
  const [query, setQuery] = useState('');
  const [modal, setModal] = useState<ModalState>({ kind: 'none' });

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return demands.filter((d) => {
      if (filter === 'buy' && d.type !== 'buy') return false;
      if (filter === 'rent' && d.type !== 'rent') return false;
      if (filter === 'near' && city !== 'All India' && d.city !== city) return false;
      if (city !== 'All India' && d.city !== city) return false;
      if (q && !`${d.title} ${d.city} ${d.quantity}`.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [demands, filter, query, city]);

  const openDemand = (id: string): Demand | undefined => demands.find((d) => d.id === id);

  const filterPills: { key: FeedFilter; label: string }[] = [
    { key: 'all', label: `All (${t('all', lang)})` },
    { key: 'buy', label: `Buy (${t('buy', lang)})` },
    { key: 'rent', label: `Rent (${t('rent', lang)})` },
    { key: 'near', label: t('nearMe', lang) },
  ];

  const chatDemand = modal.kind === 'chat' ? openDemand(modal.demandId) : undefined;
  const chatQuote = chatDemand && modal.kind === 'chat' ? chatDemand.quotes.find((q) => q.id === modal.quoteId) : undefined;
  const shareDemand = modal.kind === 'share' ? openDemand(modal.demandId) : undefined;

  return (
    <div className="min-h-screen bg-slate-50 pb-24">
      <Header />

      <main className="mx-auto max-w-3xl px-4">
        {/* SECTION A: Live Market Demands */}
        <section className="pt-5">
          <div className="flex items-center gap-2">
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-amber-400 to-rose-500 text-white shadow-md shadow-amber-500/25">
              <Flame size={18} />
            </span>
            <div>
              <h2 className="text-lg font-black leading-tight text-slate-900">🔥 {t('liveDemands', lang)}</h2>
              <p className="text-xs font-medium text-slate-500">{t('liveSub', lang)}</p>
            </div>
          </div>

          <div className="mt-3 flex gap-2 overflow-x-auto pb-1 [scrollbar-width:none] [&::-webkit-scrollbar]:hidden">
            {filterPills.map((f) => (
              <button
                key={f.key}
                onClick={() => setFilter(f.key)}
                className={`shrink-0 rounded-full px-4 py-1.5 text-sm font-bold transition active:scale-95 ${
                  filter === f.key
                    ? 'bg-indigo-600 text-white shadow-md shadow-indigo-600/25'
                    : 'border border-slate-200 bg-white text-slate-600 hover:border-indigo-300 hover:text-indigo-700'
                }`}
              >
                {f.label}
              </button>
            ))}
          </div>

          {/* SECTION B: Search */}
          <div className="sticky top-[108px] z-30 mt-3 rounded-2xl border border-slate-200 bg-white p-2 shadow-md shadow-slate-200/60">
            <div className="flex items-center gap-2">
              <Search size={18} className="ml-2 shrink-0 text-indigo-500" />
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder={t('searchPlaceholder', lang)}
                className="w-full bg-transparent py-2 pr-2 text-[15px] font-medium text-slate-900 placeholder:text-slate-400 outline-none"
              />
            </div>
          </div>

          {/* SAFETY WARNING BANNER */}
          <div className="mt-3">
            <SafetyBanner lang={lang} />
          </div>

          <div className="mt-3 grid gap-3">
            {filtered.length === 0 && (
              <div className="rounded-2xl border border-dashed border-slate-300 bg-white/70 py-10 text-center text-sm font-medium text-slate-500">
                {t('noResults', lang)}
              </div>
            )}
            {filtered.map((d) => (
              <DemandCard
                key={d.id}
                demand={d}
                lang={lang}
                onGiveQuote={() => setModal({ kind: 'quote', demandId: d.id })}
                onViewQuotes={() => setModal({ kind: 'quote', demandId: d.id })}
              />
            ))}
          </div>
        </section>

        <SafetyBanner lang={lang} />
        <Footer lang={lang} />
      </main>

      {/* SECTION C: Sticky Action Bar */}
      <div className="fixed inset-x-0 bottom-0 z-40 border-t border-slate-200 bg-white/95 p-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] backdrop-blur">
        <div className="mx-auto grid max-w-3xl grid-cols-2 gap-2.5">
          <button
            onClick={() => setModal({ kind: 'postDemand' })}
            className="rounded-2xl bg-gradient-to-r from-indigo-600 to-indigo-700 px-3 py-3.5 text-[13px] font-extrabold leading-tight text-white shadow-lg shadow-indigo-600/30 transition hover:brightness-110 active:scale-[0.98] sm:text-sm"
          >
            + {t('postDemand', lang)}
          </button>
          <button
            onClick={() => {
              if (demands.length > 0) setModal({ kind: 'quote', demandId: demands[0].id });
              else setModal({ kind: 'postDemand' });
            }}
            className="rounded-2xl bg-gradient-to-r from-emerald-600 to-emerald-700 px-3 py-3.5 text-[13px] font-extrabold leading-tight text-white shadow-lg shadow-emerald-600/30 transition hover:brightness-110 active:scale-[0.98] sm:text-sm"
          >
            + {t('postOffer', lang)}
          </button>
        </div>
      </div>

      <PostDemandModal
        open={modal.kind === 'postDemand'}
        lang={lang}
        defaultCity={city}
        onClose={() => setModal({ kind: 'none' })}
        onSubmit={(d) => {
          const created = addDemand(d);
          setModal({ kind: 'share', demandId: created.id });
        }}
      />

      {modal.kind === 'quote' && (() => {
        const d = openDemand(modal.demandId);
        return (
          <QuoteModal
            key={`${d?.id}-${d?.quotes.length}`}
            demand={d ?? null}
            lang={lang}
            onClose={() => setModal({ kind: 'none' })}
            onSubmit={(q) => d && addQuote(d.id, { ...q, demandId: d.id })}
            onOpenChat={(quoteId) => d && setModal({ kind: 'chat', demandId: d.id, quoteId })}
          />
        );
      })()}

      <ChatModal
        demand={chatDemand ?? null}
        quote={chatQuote ?? null}
        lang={lang}
        onClose={() => setModal({ kind: 'none' })}
        onSend={(text) => {
          if (chatDemand && modal.kind === 'chat') addMessage(chatDemand.id, modal.quoteId, { sender: 'buyer', text });
        }}
        onExchange={() => {
          if (chatDemand && modal.kind === 'chat') markExchanged(chatDemand.id, modal.quoteId);
        }}
      />

      <ShareDemandModal
        open={modal.kind === 'share'}
        onClose={() => setModal({ kind: 'none' })}
        demand={shareDemand ?? null}
        lang={lang}
      />
    </div>
  );
}
