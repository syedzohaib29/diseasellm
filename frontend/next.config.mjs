/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  // Produce static files in frontend/out so FastAPI can serve them in production.
  output: "export",
};

export default nextConfig;
