import { Route, Routes } from 'react-router-dom'
import Layout from './components/Layout'
import BacktestPage from './pages/BacktestPage'
import FixturesPage from './pages/FixturesPage'
import ResultsPage from './pages/ResultsPage'
import TeamsPage from './pages/TeamsPage'

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<FixturesPage />} />
        <Route path="teams" element={<TeamsPage />} />
        <Route path="results" element={<ResultsPage />} />
        <Route path="backtest" element={<BacktestPage />} />
      </Route>
    </Routes>
  )
}
