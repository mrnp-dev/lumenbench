/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        chatdark: {
          bg: "#212121",
          sidebar: "#171717",
          elevated: "#2f2f2f",
          border: "#343434",
        },
      },
    },
  },
  plugins: [],
};
