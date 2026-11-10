CREATE DATABASE IF NOT EXISTS library;
USE library;

CREATE TABLE IF NOT EXISTS books (
    id INT AUTO_INCREMENT PRIMARY KEY,
    title VARCHAR(255) NOT NULL,
    author VARCHAR(255) NOT NULL,
    `year` INT NOT NULL,
    price DECIMAL(10, 2) NOT NULL
);

-- Insert eight sample books.
INSERT INTO books (title, author, `year`, price) VALUES
('The Great Gatsby', 'F. Scott Fitzgerald', 1925, 450.00),
('To Kill a Mockingbird', 'Harper Lee', 1960, 650.00),
('1984', 'George Orwell', 1949, 550.00),
('Pride and Prejudice', 'Jane Austen', 1813, 400.00),
('The Hobbit', 'J.R.R. Tolkien', 1937, 750.00),
('Animal Farm', 'George Orwell', 1945, 350.00),
('The Alchemist', 'Paulo Coelho', 1988, 600.00),
('Harry Potter and the Philosopher''s Stone', 'J.K. Rowling', 1997, 800.00);

-- Display books with a price above 500.
SELECT *
FROM books
WHERE price > 500;

-- Display all books from highest price to lowest price.
SELECT *
FROM books
ORDER BY price DESC;

-- Count the total number of books.
SELECT COUNT(*) AS total_books
FROM books;

-- Update the price of one book. WHERE limits the update to book id 1.
UPDATE books
SET price = 475.00
WHERE id = 1;

-- Optional: verify the updated record.
SELECT *
FROM books
WHERE id = 1;
