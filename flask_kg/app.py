from flask import Flask
from flask_security import Security, SQLAlchemyUserDatastore
from models import db, User, Role
from routes import main_bp

app = Flask(__name__)
app.config['SECRET_KEY'] = 'this-is-secret-key-change-it-later'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Flask-Security 配置
app.config['SECURITY_REGISTERABLE'] = True
app.config['SECURITY_SEND_REGISTER_EMAIL'] = False
app.config['SECURITY_PASSWORD_SALT'] = 'somesalt'
app.config['SECURITY_PASSWORD_HASH'] = 'pbkdf2_sha256'
app.config['SECURITY_POST_LOGIN_VIEW'] = '/kg'
app.config['SECURITY_POST_LOGOUT_VIEW'] = '/'
app.config['SECURITY_POST_REGISTER_VIEW'] = '/kg'
app.config['SECURITY_LOGIN_USER_TEMPLATE'] = 'login.html'
app.config['SECURITY_REGISTER_USER_TEMPLATE'] = 'register.html'
app.config['SECURITY_PASSWORD_LENGTH_MIN'] = 8
app.config['SECURITY_PASSWORD_COMPLEXITY_CHECKER'] = None

# 初始化数据库
db.init_app(app)

# 创建 user_datastore
user_datastore = SQLAlchemyUserDatastore(db, User, Role)

# 注册蓝图
app.register_blueprint(main_bp)

# 初始化Security
security = Security(app, user_datastore)

# 创建表
with app.app_context():
    db.create_all()

if __name__ == '__main__':
    app.run(debug=True)