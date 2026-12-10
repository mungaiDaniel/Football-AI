import { Route, Routes } from 'react-router-dom'
import Layout from './components/Layout'
import BacktestPage from './pages/BacktestPage'
import FixturesPage from './pages/FixturesPage'
import MatchPage from './pages/MatchPage'
import NewsPage from './pages/NewsPage'
import PaperBetsPage from './pages/PaperBetsPage'
import ResultsPage from './pages/ResultsPage'
import TeamsPage from './pages/TeamsPage'

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<FixturesPage />} />
        <Route path="match/:id" element={<MatchPage />} />
        <Route path="teams" element={<TeamsPage />} />
        <Route path="results" element={<ResultsPage />} />
        <Route path="news" element={<NewsPage />} />
        <Route path="paper-bets" element={<PaperBetsPage />} />
        <Route path="backtest" element={<BacktestPage />} />
      </Route>
    </Routes>
  )
}
