import { Navigate, Route, Routes } from 'react-router-dom'
import OutputsHeader from './components/OutputsHeader'
import Landing from './pages/Landing'
import UserApp from './pages/UserApp'
import HospitalApp from './pages/hospital/HospitalApp'
import './hospital.css'

// Router shell: Landing at "/", the existing screen at "/user", the staff interface at "/hospital/:tab?".
function App() {
  return (
    <Routes>
      <Route path="/" element={<Landing />} />
      <Route
        path="/user"
        element={
          <>
            <OutputsHeader mode="user" />
            <UserApp />
          </>
        }
      />
      <Route
        path="/hospital/:tab?"
        element={
          <>
            <OutputsHeader mode="hospital" />
            <HospitalApp />
          </>
        }
      />
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  )
}

export default App
