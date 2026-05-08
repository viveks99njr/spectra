import sqlite3
import os
from datetime import datetime
import json
import hashlib

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app_data.db")

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    c = conn.cursor()
    
    # Users table
    c.execute('''
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        role TEXT DEFAULT 'doctor'
    )
    ''')
    
    # Students table
    c.execute('''
    CREATE TABLE IF NOT EXISTS students (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        first_name TEXT NOT NULL,
        last_name TEXT NOT NULL,
        age INTEGER NOT NULL,
        sex INTEGER NOT NULL,
        jaundice INTEGER NOT NULL,
        family_history INTEGER NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (user_id) REFERENCES users (id)
    )
    ''')
    
    # Screenings table
    c.execute('''
    CREATE TABLE IF NOT EXISTS screenings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id INTEGER NOT NULL,
        observer TEXT NOT NULL,
        risk_percent REAL NOT NULL,
        risk_level TEXT NOT NULL,
        confidence REAL NOT NULL,
        next_screening_date TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        answers_json TEXT NOT NULL,
        shap_top_features_json TEXT NOT NULL,
        adaptive_responses_json TEXT NOT NULL,
        followup_json TEXT NOT NULL,
        FOREIGN KEY (student_id) REFERENCES students (id)
    )
    ''')
    
    conn.commit()
    conn.close()

def hash_password(password: str) -> str:
    # simple sha256 for demo purposes, robust app would use bcrypt
    return hashlib.sha256(password.encode()).hexdigest()

def create_user(username, password):
    conn = get_db()
    c = conn.cursor()
    try:
        c.execute('INSERT INTO users (username, password_hash) VALUES (?, ?)', (username, hash_password(password)))
        conn.commit()
        return c.lastrowid
    except sqlite3.IntegrityError:
        return None
    finally:
        conn.close()

def get_user(username, password):
    conn = get_db()
    c = conn.cursor()
    c.execute('SELECT * FROM users WHERE username = ? AND password_hash = ?', (username, hash_password(password)))
    user = c.fetchone()
    conn.close()
    return dict(user) if user else None

def get_user_by_id(user_id):
    conn = get_db()
    c = conn.cursor()
    c.execute('SELECT * FROM users WHERE id = ?', (user_id,))
    user = c.fetchone()
    conn.close()
    return dict(user) if user else None

def get_students(user_id):
    conn = get_db()
    c = conn.cursor()
    c.execute('SELECT * FROM students WHERE user_id = ? ORDER BY created_at DESC', (user_id,))
    students = c.fetchall()
    conn.close()
    return [dict(s) for s in students]

def get_student(student_id):
    conn = get_db()
    c = conn.cursor()
    c.execute('SELECT * FROM students WHERE id = ?', (student_id,))
    student = c.fetchone()
    conn.close()
    return dict(student) if student else None

def create_student(user_id, first_name, last_name, age, sex, jaundice, family_history):
    conn = get_db()
    c = conn.cursor()
    created_at = datetime.now().isoformat()
    c.execute('''
        INSERT INTO students 
        (user_id, first_name, last_name, age, sex, jaundice, family_history, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (user_id, first_name, last_name, age, sex, jaundice, family_history, created_at))
    conn.commit()
    student_id = c.lastrowid
    conn.close()
    return student_id

def create_screening(student_id, observer, risk_percent, risk_level, confidence, next_date, 
                     answers, shap_features, adaptive_responses, followup):
    conn = get_db()
    c = conn.cursor()
    timestamp = datetime.now().isoformat()
    c.execute('''
        INSERT INTO screenings
        (student_id, observer, risk_percent, risk_level, confidence, next_screening_date, 
         timestamp, answers_json, shap_top_features_json, adaptive_responses_json, followup_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        student_id, observer, risk_percent, risk_level, confidence, next_date, timestamp,
        json.dumps(answers), json.dumps(shap_features), json.dumps(adaptive_responses), json.dumps(followup)
    ))
    conn.commit()
    screening_id = c.lastrowid
    conn.close()
    return screening_id

def get_screenings_for_student(student_id):
    conn = get_db()
    c = conn.cursor()
    c.execute('SELECT * FROM screenings WHERE student_id = ? ORDER BY timestamp DESC', (student_id,))
    rows = c.fetchall()
    conn.close()
    
    screenings = []
    for r in rows:
        d = dict(r)
        d['answers'] = json.loads(d['answers_json'])
        d['shap_top_features'] = json.loads(d['shap_top_features_json'])
        d['adaptive_responses'] = json.loads(d['adaptive_responses_json'])
        d['followup'] = json.loads(d['followup_json'])
        del d['answers_json'], d['shap_top_features_json'], d['adaptive_responses_json'], d['followup_json']
        screenings.append(d)
    return screenings

def get_all_screenings(user_id):
    # Get all screenings for any student belonging to this user
    conn = get_db()
    c = conn.cursor()
    c.execute('''
        SELECT sc.*, st.first_name, st.last_name 
        FROM screenings sc
        JOIN students st ON sc.student_id = st.id
        WHERE st.user_id = ?
        ORDER BY sc.timestamp DESC
    ''', (user_id,))
    rows = c.fetchall()
    conn.close()
    
    screenings = []
    for r in rows:
        d = dict(r)
        d['answers'] = json.loads(d['answers_json'])
        d['shap_top_features'] = json.loads(d['shap_top_features_json'])
        d['adaptive_responses'] = json.loads(d['adaptive_responses_json'])
        d['followup'] = json.loads(d['followup_json'])
        del d['answers_json'], d['shap_top_features_json'], d['adaptive_responses_json'], d['followup_json']
        screenings.append(d)
    return screenings

if __name__ == "__main__":
    init_db()
    print("Database initialized.")
